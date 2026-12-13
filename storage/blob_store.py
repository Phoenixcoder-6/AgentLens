"""
storage/blob_store.py — External Cloud & Local Blob Storage for Giant Payloads (>64KB)
======================================================================================
Day 79 (Phase H — Scalability, Blob Storage & Thin-Client SDK):
Offloads oversized agent step/span payloads (>64KB) out of relational tables into
content-addressed blob storage, replacing inline text with lightweight `blob://...`
reference URIs and supporting transparent lazy hydration on demand.

Supported Backends:
  - LocalBlobStore : Atomic content-addressed local disk directory (optional gzip)
  - S3BlobStore    : Amazon S3 via optional `boto3` (supports client injection)
  - GCSBlobStore   : Google Cloud Storage via optional `google-cloud-storage`
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from config import config_loader

logger = logging.getLogger("agentlens.storage.blob_store")

DEFAULT_OFFLOAD_THRESHOLD_BYTES = 65_536  # 64 KB
DEFAULT_LOCAL_BLOB_DIR = "data/blobs"
BLOB_URI_PREFIX = "blob://"
_GZIP_MAGIC = b"\x1f\x8b"


class BlobStorageError(RuntimeError):
    """Base error for AgentLens blob storage operations."""


class BlobNotFoundError(BlobStorageError):
    """Raised when a referenced blob URI does not exist in the backend."""


class BlobBackendUnavailableError(BlobStorageError):
    """Raised when a cloud blob SDK (boto3 / google-cloud-storage) is missing."""


def is_blob_uri(value: Any) -> bool:
    """Return True if `value` is an AgentLens external blob reference URI (`blob://...`)."""
    return isinstance(value, str) and value.startswith(BLOB_URI_PREFIX)


def _sanitize_segment(raw: str, fallback: str = "default") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(raw or "").strip()).strip("._")
    return cleaned[:64] if cleaned else fallback


def build_blob_key(
    tenant_id: str,
    run_id: str,
    field_name: str,
    payload: bytes,
) -> str:
    """Build a deterministic, tenant-scoped, content-addressed blob key."""
    digest = hashlib.sha256(payload).hexdigest()[:20]
    t_seg = _sanitize_segment(tenant_id, "default")
    r_seg = _sanitize_segment(run_id, "run")
    f_seg = _sanitize_segment(field_name, "payload")
    return f"{t_seg}/{r_seg}/{f_seg}_{digest}.blob"


# ─────────────────────────────────────────────────────────────────────────────
# Abstract Base Blob Store Interface
# ─────────────────────────────────────────────────────────────────────────────


class BaseBlobStore(ABC):
    """Abstract interface for external blob storage adapters (Local, S3, GCS)."""

    scheme: str = "blob"

    def make_uri(self, key: str) -> str:
        """Format a backend key as a canonical `blob://<scheme>/<key>` URI."""
        clean_key = key.lstrip("/")
        return f"{BLOB_URI_PREFIX}{self.scheme}/{clean_key}"

    def parse_key(self, uri_or_key: str) -> str:
        """Extract normalized object key from a `blob://...` URI or raw key, rejecting traversal."""
        raw = str(uri_or_key).strip()
        if raw.startswith(BLOB_URI_PREFIX):
            remainder = raw[len(BLOB_URI_PREFIX) :]
            if "/" not in remainder:
                raise BlobStorageError(f"Malformed blob URI: '{uri_or_key}'")
            uri_scheme, key = remainder.split("/", 1)
            if uri_scheme != self.scheme:
                raise BlobStorageError(
                    f"Blob URI scheme mismatch: expected '{self.scheme}', got '{uri_scheme}'"
                )
        else:
            key = raw.lstrip("/")

        normalized = key.replace("\\", "/")
        parts = [p for p in normalized.split("/") if p]
        if not parts or any(p in (".", "..") for p in parts):
            raise BlobStorageError(f"Invalid or unsafe blob key: '{uri_or_key}'")
        return "/".join(parts)

    @abstractmethod
    def put(self, key: str, data: bytes | str) -> str:
        """Persist bytes or UTF-8 string under `key` and return its `blob://...` URI."""

    @abstractmethod
    def get(self, uri_or_key: str) -> bytes:
        """Retrieve raw bytes for the given `blob://...` URI or key."""

    def get_text(self, uri_or_key: str, encoding: str = "utf-8") -> str:
        """Retrieve and decode UTF-8 text payload for the given URI or key."""
        return self.get(uri_or_key).decode(encoding)

    @abstractmethod
    def exists(self, uri_or_key: str) -> bool:
        """Return True if the blob exists in storage."""

    @abstractmethod
    def delete(self, uri_or_key: str) -> bool:
        """Delete the blob if present. Returns True if deleted, False if absent."""

    @abstractmethod
    def list_keys(self, prefix: str = "") -> list[str]:
        """List stored object keys matching optional `prefix`."""


# ─────────────────────────────────────────────────────────────────────────────
# Adapter 1: Local Disk Blob Store
# ─────────────────────────────────────────────────────────────────────────────


class LocalBlobStore(BaseBlobStore):
    """
    Content-addressed local filesystem blob store with atomic writes and optional gzip compression.
    """

    scheme: str = "local"

    def __init__(
        self,
        base_dir: str | Path = DEFAULT_LOCAL_BLOB_DIR,
        compress: bool = True,
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.compress = compress
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, uri_or_key: str) -> tuple[str, Path]:
        key = self.parse_key(uri_or_key)
        target = (self.base_dir / key).resolve()
        if not target.is_relative_to(self.base_dir):
            raise BlobStorageError(f"Path traversal blocked for key: '{key}'")
        return key, target

    def put(self, key: str, data: bytes | str) -> str:
        clean_key, target = self._resolve_path(key)
        raw_bytes = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        payload = gzip.compress(raw_bytes) if self.compress else raw_bytes

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + f".{os.getpid()}.tmp")
        try:
            tmp_path.write_bytes(payload)
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        return self.make_uri(clean_key)

    def get(self, uri_or_key: str) -> bytes:
        _key, target = self._resolve_path(uri_or_key)
        if not target.is_file():
            raise BlobNotFoundError(f"Blob not found: '{uri_or_key}'")
        raw = target.read_bytes()
        if raw.startswith(_GZIP_MAGIC):
            return gzip.decompress(raw)
        return raw

    def exists(self, uri_or_key: str) -> bool:
        try:
            _key, target = self._resolve_path(uri_or_key)
            return target.is_file()
        except BlobStorageError:
            return False

    def delete(self, uri_or_key: str) -> bool:
        _key, target = self._resolve_path(uri_or_key)
        if not target.is_file():
            return False
        target.unlink()
        return True

    def list_keys(self, prefix: str = "") -> list[str]:
        clean_prefix = prefix.replace("\\", "/").lstrip("/")
        results: list[str] = []
        if not self.base_dir.exists():
            return results
        for path in self.base_dir.rglob("*"):
            if path.is_file() and not path.name.endswith(".tmp"):
                rel = path.relative_to(self.base_dir).as_posix()
                if not clean_prefix or rel.startswith(clean_prefix):
                    results.append(rel)
        return sorted(results)


# ─────────────────────────────────────────────────────────────────────────────
# Adapter 2: Amazon S3 Blob Store
# ─────────────────────────────────────────────────────────────────────────────


class S3BlobStore(BaseBlobStore):
    """
    Amazon S3 blob store adapter using optional `boto3`.
    Supports dependency injection (`client=...`) for deterministic unit tests and S3-compatible
    endpoints (MinIO, Cloudflare R2, LocalStack).
    """

    scheme: str = "s3"

    def __init__(
        self,
        bucket: str,
        prefix: str = "agentlens-blobs",
        region_name: str | None = None,
        endpoint_url: str | None = None,
        compress: bool = True,
        client: Any = None,
    ) -> None:
        if not bucket:
            raise ValueError("S3BlobStore requires a non-empty bucket name")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.region_name = region_name
        self.endpoint_url = endpoint_url
        self.compress = compress
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import boto3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BlobBackendUnavailableError(
                "S3BlobStore requires `boto3`. Install it with `pip install boto3`."
            ) from exc
        kwargs: dict[str, Any] = {}
        if self.region_name:
            kwargs["region_name"] = self.region_name
        if self.endpoint_url:
            kwargs["endpoint_url"] = self.endpoint_url
        self._client = boto3.client("s3", **kwargs)
        return self._client

    def _full_s3_key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, key: str, data: bytes | str) -> str:
        clean_key = self.parse_key(key)
        raw_bytes = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        payload = gzip.compress(raw_bytes) if self.compress else raw_bytes
        client = self._get_client()
        client.put_object(
            Bucket=self.bucket,
            Key=self._full_s3_key(clean_key),
            Body=payload,
            ContentType="application/octet-stream",
        )
        return self.make_uri(clean_key)

    def get(self, uri_or_key: str) -> bytes:
        clean_key = self.parse_key(uri_or_key)
        client = self._get_client()
        try:
            resp = client.get_object(Bucket=self.bucket, Key=self._full_s3_key(clean_key))
            body = resp["Body"]
            raw = body.read() if hasattr(body, "read") else bytes(body)
        except Exception as exc:
            raise BlobNotFoundError(f"S3 blob not found: '{uri_or_key}' ({exc})") from exc
        if raw.startswith(_GZIP_MAGIC):
            return gzip.decompress(raw)
        return raw

    def exists(self, uri_or_key: str) -> bool:
        clean_key = self.parse_key(uri_or_key)
        client = self._get_client()
        try:
            client.head_object(Bucket=self.bucket, Key=self._full_s3_key(clean_key))
            return True
        except Exception:
            return False

    def delete(self, uri_or_key: str) -> bool:
        clean_key = self.parse_key(uri_or_key)
        if not self.exists(clean_key):
            return False
        client = self._get_client()
        client.delete_object(Bucket=self.bucket, Key=self._full_s3_key(clean_key))
        return True

    def list_keys(self, prefix: str = "") -> list[str]:
        client = self._get_client()
        clean_prefix = prefix.lstrip("/")
        full_prefix = (
            self._full_s3_key(clean_prefix)
            if clean_prefix
            else (f"{self.prefix}/" if self.prefix else "")
        )
        resp = client.list_objects_v2(Bucket=self.bucket, Prefix=full_prefix)
        contents = resp.get("Contents", []) or []
        strip_head = f"{self.prefix}/" if self.prefix else ""
        keys: list[str] = []
        for item in contents:
            k = str(item.get("Key", ""))
            if strip_head and k.startswith(strip_head):
                k = k[len(strip_head) :]
            if k:
                keys.append(k)
        return sorted(keys)


# ─────────────────────────────────────────────────────────────────────────────
# Adapter 3: Google Cloud Storage (GCS) Blob Store
# ─────────────────────────────────────────────────────────────────────────────


class GCSBlobStore(BaseBlobStore):
    """
    Google Cloud Storage blob store adapter using optional `google-cloud-storage`.
    Supports client injection (`client=...`) for deterministic unit tests.
    """

    scheme: str = "gcs"

    def __init__(
        self,
        bucket: str,
        prefix: str = "agentlens-blobs",
        project: str | None = None,
        compress: bool = True,
        client: Any = None,
    ) -> None:
        if not bucket:
            raise ValueError("GCSBlobStore requires a non-empty bucket name")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.project = project
        self.compress = compress
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google.cloud import storage as gcs_storage  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BlobBackendUnavailableError(
                "GCSBlobStore requires `google-cloud-storage`. "
                "Install it with `pip install google-cloud-storage`."
            ) from exc
        self._client = gcs_storage.Client(project=self.project)
        return self._client

    def _full_gcs_key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, key: str, data: bytes | str) -> str:
        clean_key = self.parse_key(key)
        raw_bytes = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        payload = gzip.compress(raw_bytes) if self.compress else raw_bytes
        bucket_obj = self._get_client().bucket(self.bucket)
        blob = bucket_obj.blob(self._full_gcs_key(clean_key))
        blob.upload_from_string(payload, content_type="application/octet-stream")
        return self.make_uri(clean_key)

    def get(self, uri_or_key: str) -> bytes:
        clean_key = self.parse_key(uri_or_key)
        bucket_obj = self._get_client().bucket(self.bucket)
        blob = bucket_obj.blob(self._full_gcs_key(clean_key))
        try:
            raw = bytes(blob.download_as_bytes())
        except Exception as exc:
            raise BlobNotFoundError(f"GCS blob not found: '{uri_or_key}' ({exc})") from exc
        if raw.startswith(_GZIP_MAGIC):
            return gzip.decompress(raw)
        return raw

    def exists(self, uri_or_key: str) -> bool:
        clean_key = self.parse_key(uri_or_key)
        bucket_obj = self._get_client().bucket(self.bucket)
        blob = bucket_obj.blob(self._full_gcs_key(clean_key))
        return bool(blob.exists())

    def delete(self, uri_or_key: str) -> bool:
        clean_key = self.parse_key(uri_or_key)
        bucket_obj = self._get_client().bucket(self.bucket)
        blob = bucket_obj.blob(self._full_gcs_key(clean_key))
        if not blob.exists():
            return False
        blob.delete()
        return True

    def list_keys(self, prefix: str = "") -> list[str]:
        clean_prefix = prefix.lstrip("/")
        full_prefix = (
            self._full_gcs_key(clean_prefix)
            if clean_prefix
            else (f"{self.prefix}/" if self.prefix else "")
        )
        blobs = self._get_client().list_blobs(self.bucket, prefix=full_prefix)
        strip_head = f"{self.prefix}/" if self.prefix else ""
        keys: list[str] = []
        for blob in blobs:
            k = str(getattr(blob, "name", ""))
            if strip_head and k.startswith(strip_head):
                k = k[len(strip_head) :]
            if k:
                keys.append(k)
        return sorted(keys)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration & Global Singleton Factory
# ─────────────────────────────────────────────────────────────────────────────


def _blob_config() -> dict[str, Any]:
    cfg = config_loader.get("storage", "blob_storage", {}) or {}
    return cfg if isinstance(cfg, dict) else {}


def is_blob_offloading_enabled() -> bool:
    """Return True if automatic >64KB blob offloading is enabled."""
    env_flag = os.getenv("AGENTLENS_BLOB_OFFLOAD_ENABLED")
    if env_flag is not None:
        return env_flag.strip().lower() not in ("0", "false", "no", "off")
    return bool(_blob_config().get("enabled", True))


def get_offload_threshold_bytes() -> int:
    """Return configured payload offload byte threshold (default 64KB = 65536 bytes)."""
    env_val = os.getenv("AGENTLENS_BLOB_THRESHOLD_BYTES")
    if env_val is not None:
        try:
            return max(1, int(env_val))
        except ValueError:
            pass
    return int(_blob_config().get("threshold_bytes", DEFAULT_OFFLOAD_THRESHOLD_BYTES))


_GLOBAL_BLOB_STORE: BaseBlobStore | None = None
_BLOB_STORE_LOCK = threading.Lock()


def get_blob_store(force_reload: bool = False) -> BaseBlobStore:
    """Resolve and cache the configured BaseBlobStore backend (local, s3, or gcs)."""
    global _GLOBAL_BLOB_STORE
    with _BLOB_STORE_LOCK:
        if _GLOBAL_BLOB_STORE is not None and not force_reload:
            return _GLOBAL_BLOB_STORE

        cfg = _blob_config()
        backend = (
            (os.getenv("AGENTLENS_BLOB_BACKEND") or str(cfg.get("backend", "local")))
            .strip()
            .lower()
        )
        compress = bool(cfg.get("compress", True))

        if backend == "s3":
            bucket = os.getenv("AGENTLENS_BLOB_BUCKET") or str(cfg.get("bucket", ""))
            prefix = str(cfg.get("prefix", "agentlens-blobs"))
            region = os.getenv("AWS_DEFAULT_REGION") or cfg.get("region")
            endpoint = os.getenv("AGENTLENS_S3_ENDPOINT") or cfg.get("endpoint_url")
            _GLOBAL_BLOB_STORE = S3BlobStore(
                bucket=bucket,
                prefix=prefix,
                region_name=str(region) if region else None,
                endpoint_url=str(endpoint) if endpoint else None,
                compress=compress,
            )
        elif backend == "gcs":
            bucket = os.getenv("AGENTLENS_BLOB_BUCKET") or str(cfg.get("bucket", ""))
            prefix = str(cfg.get("prefix", "agentlens-blobs"))
            project = os.getenv("GOOGLE_CLOUD_PROJECT") or cfg.get("project")
            _GLOBAL_BLOB_STORE = GCSBlobStore(
                bucket=bucket,
                prefix=prefix,
                project=str(project) if project else None,
                compress=compress,
            )
        else:
            local_dir = os.getenv("AGENTLENS_BLOB_DIR") or str(
                cfg.get("local_dir", DEFAULT_LOCAL_BLOB_DIR)
            )
            _GLOBAL_BLOB_STORE = LocalBlobStore(base_dir=local_dir, compress=compress)

        return _GLOBAL_BLOB_STORE


def set_blob_store(store: BaseBlobStore | None) -> None:
    """Explicitly inject or reset the global blob store singleton (useful for testing)."""
    global _GLOBAL_BLOB_STORE
    with _BLOB_STORE_LOCK:
        _GLOBAL_BLOB_STORE = store


# ─────────────────────────────────────────────────────────────────────────────
# Automated Payload Offloading & Transparent Lazy Hydration
# ─────────────────────────────────────────────────────────────────────────────

_OFFLOAD_STEP_FIELDS = ("input", "output", "prompt", "system_prompt", "error")
_OFFLOAD_HANDOFF_FIELDS = ("input_state", "filtered_state", "output_state")
_OFFLOAD_SPAN_FIELDS = ("input", "output", "error")


def _offload_nested(
    value: Any,
    *,
    tenant_id: str,
    run_id: str,
    field_path: str,
    store: BaseBlobStore,
    threshold_bytes: int,
    counter: list[int],
) -> Any:
    """Recursively offload string payloads exceeding `threshold_bytes` into `store`."""
    if isinstance(value, str):
        if is_blob_uri(value):
            return value
        encoded = value.encode("utf-8")
        if len(encoded) > threshold_bytes:
            key = build_blob_key(tenant_id, run_id, field_path, encoded)
            uri = store.put(key, encoded)
            counter[0] += 1
            return uri
        return value
    if isinstance(value, dict):
        return {
            k: _offload_nested(
                v,
                tenant_id=tenant_id,
                run_id=run_id,
                field_path=f"{field_path}_{k}",
                store=store,
                threshold_bytes=threshold_bytes,
                counter=counter,
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            _offload_nested(
                item,
                tenant_id=tenant_id,
                run_id=run_id,
                field_path=f"{field_path}_{idx}",
                store=store,
                threshold_bytes=threshold_bytes,
                counter=counter,
            )
            for idx, item in enumerate(value)
        ]
    return value


def offload_trace_json(
    trace_json: str,
    *,
    run_id: str,
    tenant_id: str = "default",
    blob_store: BaseBlobStore | None = None,
    threshold_bytes: int | None = None,
) -> tuple[str, int]:
    """
    Inspect a serialized `RunTrace` JSON string and offload any step/span payload fields
    exceeding `threshold_bytes` (default 64KB) to external blob storage.

    Returns:
        `(compacted_trace_json, offloaded_count)`
    """
    limit = threshold_bytes if threshold_bytes is not None else get_offload_threshold_bytes()
    if not trace_json or len(trace_json.encode("utf-8")) <= limit:
        return trace_json, 0

    try:
        parsed = json.loads(trace_json)
    except Exception:
        return trace_json, 0

    if not isinstance(parsed, dict):
        return trace_json, 0

    store = blob_store or get_blob_store()
    counter = [0]

    # Top-level expected_output
    if parsed.get("expected_output"):
        parsed["expected_output"] = _offload_nested(
            parsed["expected_output"],
            tenant_id=tenant_id,
            run_id=run_id,
            field_path="expected_output",
            store=store,
            threshold_bytes=limit,
            counter=counter,
        )

    # Offload oversized step payloads
    steps = parsed.get("steps")
    if isinstance(steps, list):
        for s_idx, step in enumerate(steps):
            if not isinstance(step, dict):
                continue
            step_num = step.get("step", s_idx + 1)
            for field_name in _OFFLOAD_STEP_FIELDS:
                if field_name in step and step[field_name]:
                    step[field_name] = _offload_nested(
                        step[field_name],
                        tenant_id=tenant_id,
                        run_id=run_id,
                        field_path=f"step{step_num}_{field_name}",
                        store=store,
                        threshold_bytes=limit,
                        counter=counter,
                    )
            handoff = step.get("handoff")
            if isinstance(handoff, dict):
                for hf in _OFFLOAD_HANDOFF_FIELDS:
                    if hf in handoff and handoff[hf]:
                        handoff[hf] = _offload_nested(
                            handoff[hf],
                            tenant_id=tenant_id,
                            run_id=run_id,
                            field_path=f"step{step_num}_{hf}",
                            store=store,
                            threshold_bytes=limit,
                            counter=counter,
                        )

    # Offload oversized span payloads
    spans = parsed.get("spans")
    if isinstance(spans, list):
        for sp_idx, span in enumerate(spans):
            if not isinstance(span, dict):
                continue
            sp_id = span.get("span_id", f"sp{sp_idx}")
            for field_name in _OFFLOAD_SPAN_FIELDS:
                if field_name in span and span[field_name]:
                    span[field_name] = _offload_nested(
                        span[field_name],
                        tenant_id=tenant_id,
                        run_id=run_id,
                        field_path=f"span_{sp_id}_{field_name}",
                        store=store,
                        threshold_bytes=limit,
                        counter=counter,
                    )
            if span.get("attributes"):
                span["attributes"] = _offload_nested(
                    span["attributes"],
                    tenant_id=tenant_id,
                    run_id=run_id,
                    field_path=f"span_{sp_id}_attrs",
                    store=store,
                    threshold_bytes=limit,
                    counter=counter,
                )

    if counter[0] == 0:
        return trace_json, 0

    return json.dumps(parsed), counter[0]


def hydrate_blob_uri(uri: str, blob_store: BaseBlobStore | None = None) -> str:
    """Transparently resolve a single `blob://...` URI back to its UTF-8 string payload."""
    if not is_blob_uri(uri):
        return uri
    store = blob_store or get_blob_store()
    return store.get_text(uri)


def hydrate_value(value: Any, blob_store: BaseBlobStore | None = None) -> Any:
    """Recursively resolve any `blob://...` URIs inside strings, dicts, or lists."""
    if is_blob_uri(value):
        return hydrate_blob_uri(value, blob_store=blob_store)
    if isinstance(value, dict):
        return {k: hydrate_value(v, blob_store=blob_store) for k, v in value.items()}
    if isinstance(value, list):
        return [hydrate_value(item, blob_store=blob_store) for item in value]
    return value


def hydrate_trace_json(trace_json: str, blob_store: BaseBlobStore | None = None) -> str:
    """
    Transparently resolve all `blob://...` references inside a persisted `trace_json` string.
    Fast-paths in O(1) without JSON parsing when no blob URIs are present.
    """
    if not trace_json or BLOB_URI_PREFIX not in trace_json:
        return trace_json
    try:
        parsed = json.loads(trace_json)
    except Exception:
        return trace_json
    hydrated = hydrate_value(parsed, blob_store=blob_store)
    return json.dumps(hydrated)
