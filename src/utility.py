import os
import sys
import json
import logging
import threading

# One GPU, two users: YOLO on the inference thread and SAM on the post-processing
# pool (SAM runs there so the next video's inference can start at once). Torch's
# MPS backend is not safe to drive from two threads at the same time, so every
# model call holds this lock. Uncontended it costs microseconds.
GPU_LOCK = threading.Lock()


_device_lock = threading.Lock()
_device_choice = None


class _QSettingsValue:
    """get/set of one QSettings key; in-memory when Qt is unavailable."""

    def __init__(self, key):
        self.key = key
        self._mem = None
        try:
            from PyQt6.QtCore import QSettings
            self._qs = QSettings("BOSL", "SharkEye_App")
        except Exception:  # noqa: BLE001 - e.g. a CLI without PyQt6
            self._qs = None

    def get(self):
        if self._qs is None:
            return self._mem
        value = self._qs.value(self.key, None)
        return None if value is None else str(value)

    def set(self, value):
        if self._qs is None:
            self._mem = value
        else:
            self._qs.setValue(self.key, value)
            self._qs.sync()


def _app_version_for_cache():
    try:
        with open(resource_path("version.json"), "r", encoding="utf-8") as f:
            data = json.load(f)
        return str(data.get("commit") or data.get("version") or "unknown")[:12]
    except (OSError, ValueError, AttributeError):
        return "dev" if not getattr(sys, "frozen", False) else "unknown"


def get_device_choice():
    """Decide the torch device once per process (see device_select) and return the
    DeviceChoice (device + reason). Thread-safe; the first caller may wait for the
    Apple GPU startup check, so call it from a background thread first."""
    global _device_choice
    with _device_lock:
        if _device_choice is not None:
            return _device_choice
        import torch
        import device_select as ds

        mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        setting = _QSettingsValue(ds.SETTING_DEVICE).get()

        def probe():
            key = ds.probe_cache_key(_app_version_for_cache(), torch.__version__)
            return ds.cached_probe(_QSettingsValue(ds.SETTING_PROBE), key, ds.run_mps_probe)

        unsupported = None
        if mps_ok and sys.platform == "darwin":
            import platform
            unsupported = ds.mps_unsupported_reason(torch.__version__, platform.mac_ver()[0])
        choice = ds.decide(os.environ, setting, torch.cuda.is_available(), mps_ok, probe,
                           mps_unsupported=unsupported)
        # PYTORCH_MPS_HIGH_WATERMARK_RATIO is deliberately left at PyTorch's default.
        # This used to force 0.0, which removes the cap on MPS memory: instead of a
        # catchable "MPS out of memory" error, macOS can run out of memory and kill
        # or hang the app (PyTorch's docs warn 0.0 "may cause system failure"). The
        # app peaks around 1.5 GB, far under the default cap. A user can still set
        # the variable themselves.
        logging.getLogger("sharkeye.device").info(
            "Processing device: %s (%s)", choice.label, choice.reason)
        _device_choice = choice
        return choice


def current_device_choice():
    """The decision already made in this process, or None (never runs the check)."""
    return _device_choice


def reset_device_choice():
    """Forget the per-process decision (the next get_device_choice decides again)."""
    global _device_choice
    with _device_lock:
        _device_choice = None


def select_torch_device():
    """The torch.device to run models on: CUDA, Apple GPU (MPS) or CPU.

    See device_select for the order of precedence (SHARKEYE_DEVICE, CUDA, CI=true,
    the Settings choice, then the Apple GPU startup check).
    """
    import torch

    return torch.device(get_device_choice().device)


def get_base_dir():
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


def get_user_data_dir():
    """Per-user writable data root (experiments, logs, synced docs).

    Used when the frozen app lives somewhere it must not write to: a
    non-writable location such as ``C:\\Program Files\\SharkEye``, or inside a
    macOS ``.app`` bundle (always, see ``get_results_dir``).
    """
    if sys.platform.startswith("win"):
        root = os.environ.get("LOCALAPPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Local"
        )
        return os.path.join(root, "SharkEye")
    if sys.platform == "darwin":
        return os.path.join(
            os.path.expanduser("~"), "Library", "Application Support", "SharkEye"
        )
    xdg = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share"
    )
    return os.path.join(xdg, "SharkEye")


def _path_is_under(path, root):
    try:
        path_abs = os.path.abspath(path)
        root_abs = os.path.abspath(root)
        return os.path.commonpath([path_abs, root_abs]) == root_abs
    except ValueError:
        return False


def _frozen_exe_is_in_program_files():
    if not sys.platform.startswith("win"):
        return False
    exe_dir = os.path.dirname(sys.executable)
    for key in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
        root = os.environ.get(key)
        if root and _path_is_under(exe_dir, root):
            return True
    return False


def _ensure_writable_dir(path):
    """Create *path* and verify this process can write into it."""
    os.makedirs(path, exist_ok=True)
    probe = os.path.join(path, ".sharkeye_write_test")
    with open(probe, "w", encoding="utf-8") as handle:
        handle.write("ok")
    os.remove(probe)


def _frozen_exe_is_in_mac_app_bundle():
    """True when the frozen executable lives inside a macOS ``.app`` bundle."""
    if sys.platform != "darwin":
        return False
    return ".app/Contents/" in os.path.abspath(sys.executable)


def _merge_move(src, dst):
    """Move *src* into *dst* without overwriting anything already at *dst*.

    Directories that exist on both sides are merged entry by entry; a file that
    already exists at the destination is left where it was (never clobbered).
    """
    import shutil

    if not os.path.exists(dst):
        shutil.move(src, dst)
        return
    if os.path.isdir(src) and os.path.isdir(dst):
        for name in os.listdir(src):
            _merge_move(os.path.join(src, name), os.path.join(dst, name))
        try:
            os.rmdir(src)
        except OSError:
            pass


_legacy_results_migrated = False


def _migrate_legacy_bundle_data(new_root):
    """One-time move of data that older macOS builds wrote inside the .app bundle.

    Builds before Dec 2026 saved ``results/`` (experiments + logs) and the synced
    ``docs/`` cache next to the executable in ``SharkEye.app/Contents/MacOS/``.
    That location is wiped whenever the app is replaced by an update and writing
    there invalidates the bundle's code signature, so results now live under the
    per-user data dir. Carry anything left behind across so "Previous Experiments"
    keeps its history. Best-effort: any failure leaves the old files in place.
    """
    global _legacy_results_migrated
    if _legacy_results_migrated:
        return
    _legacy_results_migrated = True
    exe_dir = os.path.dirname(os.path.abspath(sys.executable))
    for name in ("results", "docs"):
        legacy = os.path.join(exe_dir, name)
        if not os.path.isdir(legacy):
            continue
        try:
            _merge_move(legacy, os.path.join(new_root, name))
        except OSError:
            pass


def get_results_dir():
    if getattr(sys, 'frozen', False):
        candidates = [os.path.join(os.path.dirname(sys.executable), "results")]
        # An Inno/MSI install under Program Files is not writable without
        # elevation; skip it so startup does not PermissionError.
        if _frozen_exe_is_in_program_files():
            candidates = []
        # Never write inside a macOS .app bundle: the data would be deleted when
        # the app is updated/replaced, it breaks the code signature, and a
        # standard user cannot write to /Applications anyway.
        if _frozen_exe_is_in_mac_app_bundle():
            candidates = []
            try:
                os.makedirs(get_user_data_dir(), exist_ok=True)
                _migrate_legacy_bundle_data(get_user_data_dir())
            except OSError:
                pass
        candidates.append(os.path.join(get_user_data_dir(), "results"))
    else:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        base_dir = os.path.abspath(os.path.join(base_dir, '..'))
        candidates = [os.path.join(base_dir, "results")]

    last_error = None
    for results_dir in candidates:
        try:
            _ensure_writable_dir(results_dir)
            return results_dir
        except OSError as exc:
            last_error = exc
    raise PermissionError(
        f"Cannot create a writable results directory. Last error: {last_error}"
    ) from last_error


def resource_path(relative_path):
    """ Get the absolute path to a resource, works for dev and PyInstaller. """
    if getattr(sys, 'frozen', False):
        # Running in a PyInstaller bundle
        base_path = sys._MEIPASS
        # Check if we're in a Mac app bundle
        if sys.platform == 'darwin' and '.app' in base_path:
            # Navigate to the Resources folder in the Mac app bundle
            base_path = os.path.abspath(os.path.join(base_path, '..', 'Resources'))
    else:
        # Running in a normal Python environment
        base_path = os.path.dirname(os.path.abspath(__file__))
        # Move back one directory
        base_path = os.path.abspath(os.path.join(base_path, '..'))
    
    return os.path.join(base_path, relative_path)


def get_bundled_docs_dir():
    """Return the read-only (or repo) docs directory shipped with the app."""
    return resource_path("docs")


def get_writable_docs_dir():
    """User-writable docs cache for synced help content.

    Frozen builds cannot reliably overwrite bundled docs under _MEIPASS / Mac
    Resources, so updates land beside results/ (same writable base as experiments).
    Dev runs use the repo docs/ folder directly.
    """
    if getattr(sys, 'frozen', False):
        base_dir = os.path.dirname(get_results_dir())
        docs_dir = os.path.join(base_dir, "docs")
    else:
        docs_dir = get_bundled_docs_dir()
    os.makedirs(docs_dir, exist_ok=True)
    return docs_dir


def _docs_dir_is_complete(docs_dir):
    """True when the guide, version stamp, and at least one image are present."""
    if not docs_dir:
        return False
    guide = os.path.join(docs_dir, "USER_GUIDE_VISUAL.md")
    version = os.path.join(docs_dir, "docs_version.json")
    images_dir = os.path.join(docs_dir, "images")
    if not (os.path.isfile(guide) and os.path.isfile(version) and os.path.isdir(images_dir)):
        return False
    try:
        return any(os.path.isfile(os.path.join(images_dir, name)) for name in os.listdir(images_dir))
    except OSError:
        return False


def local_help_docs_present(docs_dir=None):
    """True when docs/USER_GUIDE_VISUAL.md and docs/images/ (with files) exist."""
    docs_dir = docs_dir or get_writable_docs_dir()
    guide = os.path.join(docs_dir, "USER_GUIDE_VISUAL.md")
    images_dir = os.path.join(docs_dir, "images")
    if not os.path.isfile(guide) or not os.path.isdir(images_dir):
        return False
    try:
        return any(os.path.isfile(os.path.join(images_dir, name)) for name in os.listdir(images_dir))
    except OSError:
        return False



def resolve_help_docs_dir():
    """Prefer the writable/synced docs cache when complete; else bundled docs."""
    writable = get_writable_docs_dir()
    if _docs_dir_is_complete(writable):
        return writable
    bundled = get_bundled_docs_dir()
    if _docs_dir_is_complete(bundled):
        return bundled
    # Fall back to whichever exists so callers can surface a clear missing-file error.
    if os.path.isdir(writable):
        return writable
    return bundled


def resolve_help_guide_path():
    """Absolute path to USER_GUIDE_VISUAL.md from the resolved docs directory."""
    return os.path.join(resolve_help_docs_dir(), "USER_GUIDE_VISUAL.md")


def read_local_doc_version(docs_dir=None):
    """Read doc_version from docs_version.json; return 0 if missing/invalid."""
    docs_dir = docs_dir or resolve_help_docs_dir()
    version_path = os.path.join(docs_dir, "docs_version.json")
    try:
        with open(version_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return int(data.get("doc_version", 0))
    except (FileNotFoundError, OSError, json.JSONDecodeError, TypeError, ValueError):
        return 0


def write_local_doc_version(doc_version, docs_dir=None):
    """Write docs_version.json into the writable docs directory."""
    docs_dir = docs_dir or get_writable_docs_dir()
    os.makedirs(docs_dir, exist_ok=True)
    version_path = os.path.join(docs_dir, "docs_version.json")
    with open(version_path, "w", encoding="utf-8") as f:
        json.dump({"doc_version": int(doc_version)}, f, indent=2)
        f.write("\n")


def _split_gcs_path(gcs_path: str) -> tuple[str, str]:
    """Split ``bucket/blob`` or ``gs://bucket/blob`` into (bucket, blob_path)."""
    path = gcs_path.strip().replace("\\", "/")
    if path.startswith("gs://"):
        path = path[len("gs://"):]
    path = path.lstrip("/")
    if "/" not in path:
        raise ValueError(f"GCS path must include a blob path after the bucket: {gcs_path!r}")
    bucket_name, blob_path = path.split("/", 1)
    return bucket_name, blob_path.rstrip("/")


def _resolve_local_path(path: str) -> str:
    """Resolve a local path; relative paths are rooted at the project/docs base."""
    if os.path.isabs(path):
        return path
    # Prefer repo-root resolution (same base as resource_path("docs/...")).
    candidate = resource_path(path)
    if os.path.exists(candidate):
        return candidate
    return os.path.abspath(path)


def post_help_docs(
    input_images: str = "docs/images",
    input_doc: str = "docs/USER_GUIDE_VISUAL.md",
    output_images: str = "sharkeye-app-build/help_docs/images",
    output_doc: str = "sharkeye-app-build/help_docs/USER_GUIDE_VISUAL.md",
    archive: str = "sharkeye-app-build/archive/help_docs",
    docs_latest_version: str = "sharkeye-app-build/docs_latest_version.json",
) -> int:
    """Upload local help docs to GCS, archiving any existing objects first.

    Existing blobs at ``output_doc`` / under ``output_images`` are copied into a
    timestamped folder under ``archive``, then deleted. After upload, reads
    ``docs_latest_version``, increments ``doc_version`` by 1, and writes it back.

    Returns the new ``doc_version``.
    """
    from datetime import datetime
    from pathlib import Path

    from google.cloud import storage

    images_dir = Path(_resolve_local_path(input_images))
    doc_path = Path(_resolve_local_path(input_doc))
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images folder not found: {images_dir}")
    if not doc_path.is_file():
        raise FileNotFoundError(f"Markdown guide not found: {doc_path}")

    image_files = [p for p in images_dir.iterdir() if p.is_file()]
    if not image_files:
        raise FileNotFoundError(f"No image files in {images_dir}")

    out_images_bucket, out_images_prefix = _split_gcs_path(output_images)
    out_doc_bucket, out_doc_blob = _split_gcs_path(output_doc)
    archive_bucket, archive_prefix = _split_gcs_path(archive)
    version_bucket, version_blob_name = _split_gcs_path(docs_latest_version)

    buckets = {out_images_bucket, out_doc_bucket, archive_bucket, version_bucket}
    if len(buckets) != 1:
        raise ValueError(
            f"All GCS destinations must share one bucket; got {sorted(buckets)}"
        )
    bucket_name = out_images_bucket

    client = storage.Client()
    bucket = client.bucket(bucket_name)

    # Collect existing help-doc blobs to archive (markdown + everything under images/).
    to_archive: list = []
    doc_blob = bucket.blob(out_doc_blob)
    if doc_blob.exists():
        to_archive.append(doc_blob)

    images_prefix = out_images_prefix.rstrip("/") + "/"
    for blob in client.list_blobs(bucket_name, prefix=images_prefix):
        if blob.name.endswith("/"):
            continue
        to_archive.append(blob)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archived = []
    for blob in to_archive:
        # Preserve path relative to help_docs/ when possible; else use basename.
        name = blob.name
        help_docs_marker = "help_docs/"
        if help_docs_marker in name:
            relative = name.split(help_docs_marker, 1)[1]
        else:
            relative = os.path.basename(name)
        archive_name = f"{archive_prefix}/{stamp}/{relative}"
        bucket.copy_blob(blob, bucket, archive_name)
        blob.delete()
        archived.append(archive_name)

    # Upload markdown.
    bucket.blob(out_doc_blob).upload_from_filename(str(doc_path))

    # Upload images (flat: local filename -> output_images/<filename>).
    uploaded_images = []
    for image_path in sorted(image_files):
        dest = f"{out_images_prefix.rstrip('/')}/{image_path.name}"
        bucket.blob(dest).upload_from_filename(str(image_path))
        uploaded_images.append(dest)

    # Bump docs_latest_version.json.
    version_blob = bucket.blob(version_blob_name)
    if version_blob.exists():
        data = json.loads(version_blob.download_as_text())
        if not isinstance(data, dict):
            data = {}
    else:
        data = {}
    current = int(data.get("doc_version", 0) or 0)
    new_version = current + 1
    data["doc_version"] = new_version
    version_blob.upload_from_string(
        json.dumps(data, indent=2) + "\n",
        content_type="application/json",
    )

    # Keep the local stamp in sync so the app does not re-download this upload.
    local_docs_dir = str(doc_path.parent)
    write_local_doc_version(new_version, docs_dir=local_docs_dir)

    print(f"Archived {len(archived)} existing object(s) under {archive_prefix}/{stamp}/")
    print(f"Uploaded {out_doc_blob}")
    print(f"Uploaded {len(uploaded_images)} image(s) under {out_images_prefix}/")
    print(f"Bumped {version_blob_name}: doc_version {current} -> {new_version}")
    print(f"Wrote local docs_version.json ({new_version}) under {local_docs_dir}")
    return new_version


def get_video_path(video_name):
    """
    Get the correct path for a video file.
    First, check if the video exists in the originally selected location.
    If not found, check in the data directory.
    """
    # First, check if the video_name is already a full path
    if os.path.isfile(video_name):
        return video_name
    return resource_path(os.path.join('data', video_name))
