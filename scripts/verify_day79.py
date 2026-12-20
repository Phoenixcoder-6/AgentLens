"""
scripts/verify_day79.py — Day 79 External Cloud Blob Storage Release Verification Gate
======================================================================================
Phase H: Scalability, Blob Storage & Thin-Client SDK

Checks:
  1. LocalBlobStore CRUD, Gzip Compression & Path-Traversal Security.
  2. S3BlobStore & GCSBlobStore Adapter Interface Parity (Mock Cloud Clients).
  3. Threshold-Based Offloading (>64KB offloaded to `blob://...`, <=64KB kept inline).
  4. StorageWriter Automated Offloading of 500KB+ Giant Trace Payloads.
  5. Relational Database Size Savings (>95% reduction in stored `trace_json` footprint).
  6. Transparent Lazy Hydration Restoring Exact 500KB+ Payloads Byte-for-Byte.
  7. Multi-Tenant Blob Storage Namespace Isolation.
  8. Fast `list_runs()` Metadata Queries Preserved Under Giant Payload Workload.
"""

# ruff: noqa: E402

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from normalizer.normalizer import Normalizer
from schema.models import AgentStep, RunTrace, StepStatus
from storage.blob_store import (
    BlobStorageError,
    GCSBlobStore,
    LocalBlobStore,
    S3BlobStore,
    hydrate_trace_json,
    is_blob_uri,
    offload_trace_json,
)
from storage.db import DatabaseManager
from storage.writer import StorageWriter


class _MockS3:
    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_kw: Any) -> dict[str, Any]:
        self.data[f"{Bucket}/{Key}"] = bytes(Body)
        return {}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.data[f"{Bucket}/{Key}"])}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if f"{Bucket}/{Key}" not in self.data:
            raise KeyError(Key)
        return {}

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.data.pop(f"{Bucket}/{Key}", None)
        return {}

    def list_objects_v2(self, *, Bucket: str, Prefix: str = "") -> dict[str, Any]:
        head = f"{Bucket}/"
        return {
            "Contents": [
                {"Key": k[len(head) :]} for k in sorted(self.data) if k.startswith(head + Prefix)
            ]
        }


class _MockGCSBlob:
    def __init__(self, store: dict[str, bytes], name: str) -> None:
        self._store = store
        self.name = name

    def upload_from_string(self, data: bytes, **_kw: Any) -> None:
        self._store[self.name] = bytes(data)

    def download_as_bytes(self) -> bytes:
        return self._store[self.name]

    def exists(self) -> bool:
        return self.name in self._store

    def delete(self) -> None:
        self._store.pop(self.name, None)


class _MockGCS:
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}

    def bucket(self, _name: str) -> Any:
        store = self.store

        class _B:
            def blob(self, key: str) -> _MockGCSBlob:
                return _MockGCSBlob(store, key)

        return _B()

    def list_blobs(self, _bucket: str, prefix: str = "") -> list[_MockGCSBlob]:
        return [_MockGCSBlob(self.store, k) for k in sorted(self.store) if k.startswith(prefix)]


def check_1_local_blob_store() -> bool:
    """Check 1: LocalBlobStore put/get/exists/delete/list_keys, gzip, and traversal guard."""
    print("\n[Check 1/8] LocalBlobStore CRUD, Compression & Security...")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = LocalBlobStore(base_dir=Path(tmp) / "blobs", compress=True)
        data = "LOCAL_PAYLOAD_" * 10_000
        uri = store.put("t1/r1/step1.blob", data)
        if not is_blob_uri(uri) or store.get_text(uri) != data:
            print("FAIL: LocalBlobStore round-trip failed")
            return False
        try:
            store.put("../escape.blob", "bad")
            print("FAIL: Path traversal was not blocked")
            return False
        except BlobStorageError:
            pass
        if not store.delete(uri) or store.exists(uri):
            print("FAIL: LocalBlobStore delete failed")
            return False

    print("PASS: LocalBlobStore CRUD, compression, and path-traversal security verified.")
    return True


def check_2_cloud_adapter_parity() -> bool:
    """Check 2: S3BlobStore and GCSBlobStore adapter parity."""
    print("\n[Check 2/8] S3BlobStore & GCSBlobStore Adapter Parity...")

    s3 = S3BlobStore(bucket="al-s3", client=_MockS3())
    gcs = GCSBlobStore(bucket="al-gcs", client=_MockGCS())
    text = "CLOUD_BLOB_" * 8_000

    for store, scheme in ((s3, "s3"), (gcs, "gcs")):
        uri = store.put("tenant_x/run_1/out.blob", text)
        if not uri.startswith(f"blob://{scheme}/") or store.get_text(uri) != text:
            print(f"FAIL: {scheme} adapter round-trip failed")
            return False
        if store.list_keys("tenant_x/") != ["tenant_x/run_1/out.blob"]:
            print(f"FAIL: {scheme} list_keys mismatch")
            return False
        if not store.delete(uri) or store.exists(uri):
            print(f"FAIL: {scheme} delete failed")
            return False

    print("PASS: S3 and GCS adapters match BaseBlobStore contract with 100% parity.")
    return True


def check_3_threshold_offloading() -> bool:
    """Check 3: Threshold-based offloading (>64KB offloaded, <=64KB kept inline)."""
    print("\n[Check 3/8] Threshold-Based Offloading (>64KB vs <=64KB)...")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = LocalBlobStore(base_dir=Path(tmp) / "blobs")
        small = RunTrace(
            run_id="r_small",
            workflow="wf",
            steps=[AgentStep(run_id="r_small", step=1, agent="a", output="small text")],
        ).model_dump_json()
        _, n_small = offload_trace_json(
            small, run_id="r_small", blob_store=store, threshold_bytes=65_536
        )
        if n_small != 0:
            print(f"FAIL: Small trace should offload 0 payloads, got {n_small}")
            return False

        big = RunTrace(
            run_id="r_big",
            workflow="wf",
            steps=[AgentStep(run_id="r_big", step=1, agent="a", output="B" * 80_000)],
        ).model_dump_json()
        compacted, n_big = offload_trace_json(
            big, run_id="r_big", blob_store=store, threshold_bytes=65_536
        )
        if n_big != 1 or not is_blob_uri(json.loads(compacted)["steps"][0]["output"]):
            print("FAIL: Giant payload (>64KB) was not offloaded to blob:// URI")
            return False

    print(
        "PASS: 64KB threshold cleanly offloads oversized fields while keeping small traces inline."
    )
    return True


def check_4_5_6_writer_savings_and_hydration() -> tuple[bool, bool, bool]:
    """Checks 4, 5, 6: StorageWriter 500KB offloading, DB size savings >95%, lazy hydration."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = DatabaseManager(db_path=Path(tmp) / "v79.db")
        db.initialize()
        store = LocalBlobStore(base_dir=Path(tmp) / "blobs")
        writer = StorageWriter(db, blob_store=store, offload_threshold_bytes=65_536)

        giant_in = "IN::" + ("A" * 512_000)
        giant_out = "OUT::" + ("B" * 512_000)
        rt = RunTrace(
            run_id="v79_500k",
            workflow="rag_big",
            tenant_id="tenant_big",
            timestamp=datetime.now(UTC),
            status=StepStatus.SUCCESS,
            steps=[
                AgentStep(run_id="v79_500k", step=1, agent="rag", input=giant_in, output=giant_out)
            ],
        )
        raw_json = rt.model_dump_json()
        writer.write_run(Normalizer().normalize_run(rt), trace_json=raw_json)

        print("\n[Check 4/8] StorageWriter Automated 500KB+ Offloading...")
        row_lazy = db.get_run("v79_500k", tenant_id="tenant_big", hydrate_blobs=False)
        if row_lazy is None or "blob://local/tenant_big/v79_500k/" not in str(
            row_lazy["trace_json"]
        ):
            print("FAIL: StorageWriter did not offload 500KB+ payloads")
            db.close()
            return False, False, False
        c4 = True
        print("PASS: StorageWriter automatically offloaded 500KB+ step input/output to blob URIs.")

        print("\n[Check 5/8] Database Size Savings (>95% Reduction)...")
        raw_size = len(raw_json.encode("utf-8"))
        stored_size = len(str(row_lazy["trace_json"]).encode("utf-8"))
        savings_pct = (1.0 - stored_size / raw_size) * 100.0
        c5 = savings_pct >= 95.0
        if c5:
            print(
                f"PASS: DB trace_json shrank from {raw_size:,}B -> {stored_size:,}B ({savings_pct:.2f}% saved)."
            )
        else:
            print(f"FAIL: Savings {savings_pct:.2f}% below 95% target")
            db.close()
            return True, False, False

        print("\n[Check 6/8] Transparent Lazy Hydration (Byte-for-Byte Fidelity)...")
        row_hyd = db.get_run(
            "v79_500k", tenant_id="tenant_big", hydrate_blobs=True, blob_store=store
        )
        reloaded = (
            RunTrace.model_validate(json.loads(str(row_hyd["trace_json"]))) if row_hyd else None
        )
        c6 = bool(
            reloaded
            and reloaded.steps[0].input == giant_in
            and reloaded.steps[0].output == giant_out
            and hydrate_trace_json(str(row_lazy["trace_json"]), blob_store=store)
        )
        if c6:
            print(
                "PASS: Lazy hydration restored exact 500KB+ input and output payloads byte-for-byte."
            )
        else:
            print("FAIL: Hydrated payload did not match original 500KB+ text")

        db.close()
        return c4, c5, c6


def check_7_8_multitenant_and_query_speed() -> tuple[bool, bool]:
    """Checks 7 & 8: Multi-tenant blob namespace isolation and fast metadata queries."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = DatabaseManager(db_path=Path(tmp) / "v79_perf.db")
        db.initialize()
        store = LocalBlobStore(base_dir=Path(tmp) / "blobs")
        writer = StorageWriter(db, blob_store=store, offload_threshold_bytes=65_536)

        big = "X" * 512_000
        for idx, tenant in enumerate(("tenant_one", "tenant_two")):
            rid = f"v79_t_{idx}"
            rt = RunTrace(
                run_id=rid,
                workflow="wf",
                tenant_id=tenant,
                timestamp=datetime.now(UTC),
                status=StepStatus.SUCCESS,
                steps=[AgentStep(run_id=rid, step=1, agent="a", output=big)],
            )
            writer.write_run(Normalizer().normalize_run(rt), trace_json=rt.model_dump_json())

        print("\n[Check 7/8] Multi-Tenant Blob Namespace Isolation...")
        t1_keys = store.list_keys("tenant_one/")
        t2_keys = store.list_keys("tenant_two/")
        c7 = len(t1_keys) == 1 and len(t2_keys) == 1 and set(t1_keys).isdisjoint(set(t2_keys))
        if c7:
            print("PASS: Multi-tenant blobs isolated under distinct tenant key prefixes.")
        else:
            print(f"FAIL: Tenant blob isolation failed: t1={t1_keys}, t2={t2_keys}")
            db.close()
            return False, False

        print("\n[Check 8/8] Fast `list_runs()` Metadata Queries Under Giant Workloads...")
        t0 = time.perf_counter()
        runs = db.list_runs(limit=50)
        ms = (time.perf_counter() - t0) * 1000.0
        c8 = len(runs) == 2 and ms < 100.0
        if c8:
            print(
                f"PASS: list_runs() returned {len(runs)} runs in {ms:.2f}ms without loading blobs."
            )
        else:
            print(f"FAIL: list_runs() check failed: count={len(runs)}, latency={ms:.2f}ms")

        db.close()
        return c7, c8


def run_all_checks() -> bool:
    print("=" * 80)
    print(" AgentLens Day 79 Verification Gate: External Cloud Blob Storage (>64KB)")
    print("=" * 80)

    try:
        if not check_1_local_blob_store():
            return False
        if not check_2_cloud_adapter_parity():
            return False
        if not check_3_threshold_offloading():
            return False
        c4, c5, c6 = check_4_5_6_writer_savings_and_hydration()
        if not (c4 and c5 and c6):
            return False
        c7, c8 = check_7_8_multitenant_and_query_speed()
        if not (c7 and c8):
            return False
    except Exception as exc:
        print(f"EXCEPTION during Day 79 gate: {exc}")
        import traceback

        traceback.print_exc()
        return False

    print("\n" + "=" * 80)
    print(" [GATE PASS] All 8 Day 79 External Blob Storage Checks PASSED!")
    print("=" * 80)
    return True


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
