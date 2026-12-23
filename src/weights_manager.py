"""Find the model weights, and download the missing ones.

Used by the app (automatic download on first run, see ``ModelLoader``) and by
``model_weights/download_models_from_gcs.py``. Plain Python, no Qt, so it works from
source and in the frozen PyInstaller app.

Where weights live:
- **Bundled / dev checkout**: ``resource_path('model_weights/<name>')`` (the repo's
  ``model_weights/`` from source; the bundle's Resources in a built app).
- **Downloaded by the app**: the same ``model_weights/`` folder from source when it is
  writable; in a frozen app (never write inside the bundle) or a read-only checkout,
  ``<user data dir>/model_weights`` (macOS: ``~/Library/Application Support/SharkEye/
  model_weights``; Windows: ``%LOCALAPPDATA%\\SharkEye\\model_weights``).
``weight_path(name)`` returns the first location that holds the file, else where a
download would put it.

Downloads go to ``<name>.part`` and are renamed into place only after the size and
the MD5 that the bucket reports (``x-goog-hash``) both match, so a half-finished or
corrupt file is never loaded.
"""
import base64
import errno
import hashlib
import os
import shutil
import sys
import threading

from utility import get_user_data_dir, resource_path

DETECTOR = "runs-detect-train-weights-best.pt"
SAM_FP32 = "sam_vit_b_01ec64.pth"
SAM_FP16 = "sam_vit_b_01ec64_fp16.pth"  # derived locally from SAM_FP32 (half the size)

# Signed-URL endpoint: returns {blob name: signed GET url} for the sharkeye-app-models
# bucket. No Google credentials needed. Overridable to test the failure path.
SIGNED_URL_API = "https://us-central1-sharkeye-329715.cloudfunctions.net/sign-up?request=models"
API_URL_ENV = "SHARKEYE_WEIGHTS_API_URL"

_CHUNK = 1 << 20
_CONNECT_TIMEOUT = 15
_READ_TIMEOUT = 60
# Never fill the disk to the last byte: keep this much free after the download.
_DISK_MARGIN = 200 * 1024 * 1024


class WeightsDownloadError(Exception):
    """A download failed. ``reason`` is one of: offline, refused, disk, corrupt,
    cancelled, other. ``folder`` is where the weights were being written."""

    def __init__(self, reason, message, folder=None):
        super().__init__(message)
        self.reason = reason
        self.folder = folder


def bundled_dir():
    return resource_path("model_weights")


def user_weights_dir():
    return os.path.join(get_user_data_dir(), "model_weights")


def _dir_is_writable(path):
    probe = path if os.path.isdir(path) else os.path.dirname(path)
    return os.path.isdir(probe) and os.access(probe, os.W_OK)


def download_dir():
    """Where the app downloads missing weights to."""
    if not getattr(sys, "frozen", False) and _dir_is_writable(bundled_dir()):
        return bundled_dir()
    return user_weights_dir()


def _candidate_dirs():
    dirs = [bundled_dir(), user_weights_dir()]
    return list(dict.fromkeys(os.path.abspath(d) for d in dirs))


def find_weight(name):
    """Absolute path of an existing weight file, or None."""
    for d in _candidate_dirs():
        p = os.path.join(d, name)
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return p
    return None


def weight_path(name):
    """Where ``name`` is, or where a download will put it."""
    return find_weight(name) or os.path.join(download_dir(), name)


def detector_path():
    return weight_path(DETECTOR)


def sam_checkpoint_path():
    """The fp16 SAM file when present (what the built app ships), else the fp32 one."""
    return find_weight(SAM_FP16) or weight_path(SAM_FP32)


def missing_weights():
    """Bucket blob names the app still needs. SAM counts as present in either precision."""
    missing = []
    if not find_weight(DETECTOR):
        missing.append(DETECTOR)
    if not (find_weight(SAM_FP16) or find_weight(SAM_FP32)):
        missing.append(SAM_FP32)
    return missing


def _md5_from_headers(headers):
    """Base64 MD5 from GCS ``x-goog-hash`` ("crc32c=..., md5=..."), or None."""
    raw = headers.get("x-goog-hash") or ""
    for part in raw.split(","):
        k, _, v = part.strip().partition("=")
        if k == "md5" and v:
            return v
    return None


def fetch_signed_urls(timeout=(_CONNECT_TIMEOUT, _READ_TIMEOUT)):
    import requests

    api_url = os.environ.get(API_URL_ENV) or SIGNED_URL_API
    try:
        response = requests.get(api_url, timeout=timeout)
        response.raise_for_status()
        urls = response.json()
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        raise WeightsDownloadError(
            "refused", f"The model server refused the request (HTTP {code}).") from e
    except (requests.ConnectionError, requests.Timeout) as e:
        raise WeightsDownloadError(
            "offline", "Could not reach the model server. Check the internet connection.") from e
    except ValueError as e:
        raise WeightsDownloadError("other", f"The model server sent an invalid reply: {e}") from e
    if not isinstance(urls, dict) or not urls:
        raise WeightsDownloadError("other", "The model server listed no model files.")
    return urls


def _download_one(url, dest, on_bytes, cancel, session):
    """Stream ``url`` to ``dest`` via ``dest + '.part'``; verify size + MD5; rename."""
    import requests

    tmp = dest + ".part"
    try:
        with session.get(url, stream=True, timeout=(_CONNECT_TIMEOUT, _READ_TIMEOUT)) as r:
            r.raise_for_status()
            expected_size = int(r.headers.get("x-goog-stored-content-length")
                                or r.headers.get("content-length") or 0)
            expected_md5 = _md5_from_headers(r.headers)
            md5 = hashlib.md5()
            got = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=_CHUNK):
                    if cancel is not None and cancel.is_set():
                        raise WeightsDownloadError("cancelled", "Download cancelled.")
                    if not chunk:
                        continue
                    f.write(chunk)
                    md5.update(chunk)
                    got += len(chunk)
                    on_bytes(len(chunk))
        name = os.path.basename(dest)
        if expected_size and got != expected_size:
            raise WeightsDownloadError(
                "corrupt", f"{name}: got {got} of {expected_size} bytes (connection dropped?).")
        if expected_md5 and base64.b64encode(md5.digest()).decode() != expected_md5:
            raise WeightsDownloadError("corrupt", f"{name}: checksum mismatch after download.")
        os.replace(tmp, dest)
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        raise WeightsDownloadError(
            "refused", f"The model server refused the download (HTTP {code}).") from e
    except (requests.ConnectionError, requests.Timeout) as e:
        raise WeightsDownloadError(
            "offline", "The connection to the model server was lost during the download.") from e
    except OSError as e:
        if e.errno == errno.ENOSPC:
            raise WeightsDownloadError("disk", "The disk is full.") from e
        raise WeightsDownloadError("other", f"Could not write {dest}: {e}") from e
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _expected_size(session, url):
    """Size of a signed-URL object from a 1-byte range request (HEAD is not signed)."""
    try:
        with session.get(url, headers={"Range": "bytes=0-0"}, stream=True,
                         timeout=(_CONNECT_TIMEOUT, _READ_TIMEOUT)) as r:
            r.raise_for_status()
            size = r.headers.get("x-goog-stored-content-length")
            if size:
                return int(size)
            total = (r.headers.get("content-range") or "").rpartition("/")[2]
            return int(total) if total.isdigit() else 0
    except Exception:
        return 0


def make_fp16_sam(src, dst):
    """fp16 copy of the SAM checkpoint (half the size; the loader casts back to fp32)."""
    import torch

    state = torch.load(src, map_location="cpu", weights_only=True)
    half = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
    tmp = dst + ".tmp"
    torch.save(half, tmp)
    os.replace(tmp, dst)
    return dst


def download_weights(names=None, dest_dir=None, progress=None, cancel=None, make_fp16=True):
    """Download ``names`` (default: ``missing_weights()``) into ``dest_dir`` (default:
    ``download_dir()``) from the signed-URL API. Returns the paths written.

    ``progress(done_bytes, total_bytes, name)`` is called as bytes arrive (total is 0
    when unknown). ``cancel`` is an optional ``threading.Event``. Raises
    ``WeightsDownloadError`` on any failure. A file is replaced only by a complete,
    verified download, never by a partial one.
    """
    import requests

    names = list(missing_weights() if names is None else names)
    dest_dir = dest_dir or download_dir()
    if not names:
        return []
    try:
        os.makedirs(dest_dir, exist_ok=True)
    except OSError as e:
        raise WeightsDownloadError("other", f"Cannot create {dest_dir}: {e}", dest_dir) from e

    try:
        urls = fetch_signed_urls()
        unknown = [n for n in names if n not in urls]
        if unknown:
            raise WeightsDownloadError(
                "other", f"The model server does not list: {', '.join(unknown)}")
        with requests.Session() as session:
            sizes = {n: _expected_size(session, urls[n]) for n in names}
            total = sum(sizes.values()) if all(sizes.values()) else 0
            if total:
                free = shutil.disk_usage(dest_dir).free
                if free < total + _DISK_MARGIN:
                    raise WeightsDownloadError(
                        "disk", f"Not enough free disk space: the models need "
                                f"{total / 1e6:.0f} MB and only {free / 1e6:.0f} MB is free.")
            done = [0]
            lock = threading.Lock()
            written = []
            for n in names:
                def on_bytes(k, _n=n):
                    with lock:
                        done[0] += k
                    if progress:
                        progress(done[0], total, _n)
                dest = os.path.join(dest_dir, n)
                _download_one(urls[n], dest, on_bytes, cancel, session)
                written.append(dest)
    except WeightsDownloadError as e:
        e.folder = e.folder or dest_dir
        raise

    sam32 = os.path.join(dest_dir, SAM_FP32)
    if make_fp16 and SAM_FP32 in names and not find_weight(SAM_FP16):
        try:
            written.append(make_fp16_sam(sam32, os.path.join(dest_dir, SAM_FP16)))
        except Exception:
            # The fp32 file works on its own; the fp16 copy only saves load time/disk.
            pass
    return written
