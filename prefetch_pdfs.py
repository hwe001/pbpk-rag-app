"""Build-time prefetch: download all source PDFs from Blob into the local
PDF cache, mirroring ensure_database()'s bake-into-the-build-artifact trick
for the SQLite file. Run this from the Render Build Command (after
`pip install -r requirements.txt`) with PBPK_PDF_CACHE pointed at a
repo-relative path so the files persist across cold starts/spin-downs
instead of being re-fetched from Blob per figure request.

Idempotent: skips any file already present with a matching size, so re-runs
on later builds only fetch what's new/changed.
"""
from __future__ import annotations

import os
from pathlib import Path

from azure.storage.blob import ContainerClient

from main import DEFAULT_PDF_CACHE, env_any, load_env_file


def main() -> None:
    load_env_file()
    connection_string = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if not connection_string:
        raise RuntimeError("AZURE_STORAGE_CONNECTION_STRING is not set")

    container = env_any("AZURE_STORAGE_CONTAINER", default="pbpk-rag")
    prefix = env_any("PBPK_PDF_BLOB_PREFIX", default="sources/")
    cache_dir = Path(os.environ.get("PBPK_PDF_CACHE", str(DEFAULT_PDF_CACHE)))
    cache_dir.mkdir(parents=True, exist_ok=True)

    cc = ContainerClient.from_connection_string(conn_str=connection_string, container_name=container)
    blobs = list(cc.list_blobs(name_starts_with=prefix))
    print(f"prefetching {len(blobs)} PDFs from blob prefix '{prefix}' into {cache_dir}")

    fetched = 0
    skipped = 0
    for blob in blobs:
        name = Path(blob.name).name
        target = cache_dir / name
        if target.exists() and target.stat().st_size == blob.size:
            skipped += 1
            continue
        bc = cc.get_blob_client(blob.name)
        with target.open("wb") as handle:
            stream = bc.download_blob()
            stream.readinto(handle)
        fetched += 1

    print(f"done: fetched {fetched}, already-cached {skipped}")


if __name__ == "__main__":
    main()
