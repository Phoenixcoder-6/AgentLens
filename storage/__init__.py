"""
storage package — Storage Adapters and Database Managers
=========================================================
AgentLens v2.0 pluggable storage layer with v2.1 fail-loud resilience.
"""

from storage.base_adapter import BaseStorageAdapter, get_storage_adapter
from storage.blob_store import (
    BaseBlobStore,
    BlobBackendUnavailableError,
    BlobNotFoundError,
    BlobStorageError,
    GCSBlobStore,
    LocalBlobStore,
    S3BlobStore,
    get_blob_store,
    hydrate_blob_uri,
    hydrate_trace_json,
    is_blob_uri,
    offload_trace_json,
)
from storage.db import DatabaseManager
from storage.postgres_adapter import (
    PostgresConnectionError,
    PostgresDriverMissingError,
    PostgreSQLStorageAdapter,
    PostgresStorageError,
)
from storage.sqlite_adapter import SQLiteStorageAdapter
from storage.writer import StorageWriter

__all__ = [
    "BaseBlobStore",
    "BaseStorageAdapter",
    "BlobBackendUnavailableError",
    "BlobNotFoundError",
    "BlobStorageError",
    "DatabaseManager",
    "GCSBlobStore",
    "LocalBlobStore",
    "PostgreSQLStorageAdapter",
    "PostgresConnectionError",
    "PostgresDriverMissingError",
    "PostgresStorageError",
    "S3BlobStore",
    "SQLiteStorageAdapter",
    "StorageWriter",
    "get_blob_store",
    "get_storage_adapter",
    "hydrate_blob_uri",
    "hydrate_trace_json",
    "is_blob_uri",
    "offload_trace_json",
]
