"""Version check and help-docs sync against the Cloud Function (no Qt, no widgets).

Moved from ``VersionCheckThread.run`` / ``DocsSyncThread.run`` in sharkeye_app.py. The
GUI runs them on a background thread (``sharkeye.ui.background.BackgroundTask``).
``http`` is the ``requests`` module or anything with the same ``get``, for tests.
"""
import os

import requests

from utility import (get_writable_docs_dir, local_help_docs_present, read_local_doc_version,
                     write_local_doc_version)

# Network timeouts (seconds): version check, docs manifest, one docs file.
VERSION_CHECK_TIMEOUT_S = 10
DOCS_CHECK_TIMEOUT_S = 15
DOCS_FILE_TIMEOUT_S = 60


def check_version(endpoint, os_key, commit, http=requests):
    """True if a newer build exists for ``os_key``. Raises on any network/HTTP error.

    The endpoint returns a JSON boolean: true == up to date, false == update available."""
    response = http.get(
        endpoint,
        params={
            "request": "check_version",
            "user_os": os_key,
            "latest_commit": commit,
        },
        timeout=VERSION_CHECK_TIMEOUT_S,
    )
    response.raise_for_status()
    return not bool(response.json())


def sync_help_docs(endpoint, docs_dir=None, http=requests):
    """Compare the local help-docs version with the cloud and download updates.

    Returns True if files were updated, False if already up to date. Raises on any
    error; the local version stamp is bumped only after every file has landed, so a
    failed sync retries next time. Never opens a browser."""
    docs_dir = docs_dir or get_writable_docs_dir()
    if local_help_docs_present(docs_dir):
        params = {
            "request": "check_docs",
            "doc_version": read_local_doc_version(docs_dir),
        }
    else:
        # Missing guide/images: fetch latest without a version compare.
        params = {"request": "request_latest"}

    response = http.get(endpoint, params=params, timeout=DOCS_CHECK_TIMEOUT_S)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Unexpected check_docs response shape")

    if payload.get("up_to_date", False):
        return False

    files = payload.get("files") or {}
    latest_version = payload.get("doc_version")
    if not files or latest_version is None:
        raise ValueError("check_docs response missing files or doc_version")

    for relative_name, signed_url in files.items():
        # Reject path traversal from unexpected blob keys.
        relative_name = relative_name.replace("\\", "/").lstrip("/")
        if ".." in relative_name.split("/"):
            raise ValueError(f"Invalid docs path: {relative_name}")

        dest_path = os.path.join(docs_dir, *relative_name.split("/"))
        parent = os.path.dirname(dest_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        file_response = http.get(signed_url, timeout=DOCS_FILE_TIMEOUT_S)
        file_response.raise_for_status()

        # Write via temp file then replace so partial downloads don't corrupt.
        tmp_path = dest_path + ".tmp"
        with open(tmp_path, "wb") as f:
            f.write(file_response.content)
        os.replace(tmp_path, dest_path)

    # Only bump the stamp after every file lands so a failed sync retries.
    write_local_doc_version(int(latest_version), docs_dir=docs_dir)
    return True
