"""Experiment upload to the Cloud Function: label refresh, zip, upload state and the
retrying POST (moved verbatim from sharkeye_app.py).

No Qt and no widgets: ``upload_batch`` is the blocking batch; ``sharkeye.ui.upload`` runs it
on a background thread (``UploadJob``) and shows the progress and summary dialogs.
"""
import hashlib
import json
import os
import random
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import requests

import review_status as rs
from log_config import get_logger
from utility import get_results_dir
from sharkeye.config import UPLOAD_API_URL  # noqa: F401 (re-exported)
from sharkeye.domain.labels import label_to_yolo_class
from sharkeye.formatting import _csv_value_is_empty

# Same logger name as before the move, so log lines read exactly as they did.
logger = get_logger("sharkeye.app")


# Experiment uploads go to a Cloud Function whose HTTP request is size-limited, so every
# image is downscaled to <=1080p before zipping. 1080p JPGs are ~150-300 KB each. The
# length-measurement artifacts (frames/, masks/) stay full-res on disk; shark_frames/ (the
# per-shark training set) is now written at <=1080p directly (see encode_track_clips) since
# that's all the uploader would keep anyway, so the re-encode below is usually a no-op for
# those. bounding_boxes/ is intentionally excluded: it was a burned-in duplicate of frames/
# reconstructable from the YOLO label + CSV, and is no longer generated.
UPLOAD_FOLDERS = ['detection_results', 'false_positives',
                  'frames', 'masks', 'shark_frames', rs.DELETED_TRACKS_DIR]
UPLOAD_IMAGE_MAX_W = 1920
UPLOAD_IMAGE_MAX_H = 1080


def _downscale_image_bytes(path, max_w=UPLOAD_IMAGE_MAX_W, max_h=UPLOAD_IMAGE_MAX_H):
    """Return JPG bytes for `path` scaled to fit (max_w, max_h) keeping aspect.

    Returns None on any failure so the caller can fall back to shipping the file
    verbatim. Images already within bounds are still re-encoded (harmless, keeps one
    code path)."""
    try:
        img = cv2.imread(path)
        if img is None:
            return None
        h, w = img.shape[:2]
        scale = min(max_w / w, max_h / h, 1.0)
        if scale < 1.0:
            img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                             interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return enc.tobytes() if ok else None
    except Exception:
        return None


def refresh_yolo_labels_from_csv(experiment_dir):
    """Bake the reviewer's corrected labels into the YOLO .txt class column before upload.

    Frames are written at inference time as class 0 (shark). The reviewer may then relabel
    a track (Kelp, Boat, …); those corrections are persisted to detection_results/*.csv.
    Here we map each track's current label -> class id (label_to_yolo_class) and rewrite
    the class token of every frame_*.txt for that track, leaving the geometry untouched, so
    the uploaded dataset trains on the corrected classes. Best-effort per track.

    Each track's meta.json also gets 'label', 'review_status' and 'human_checked', so the
    training side can keep only human-checked tracks (confirmed / relabelled). Tracks a
    reviewer deleted are read from deleted_tracks/ and marked 'deleted'; a track with no
    CSV row at all (deleted before review status existed) is marked 'deleted' too."""
    frames_root = os.path.join(experiment_dir, "shark_frames")
    if not os.path.isdir(frames_root):
        return
    by_track = rs.review_rows_by_track(experiment_dir)
    for dir_name in os.listdir(frames_root):
        track_dir = os.path.join(frames_root, dir_name)
        if not os.path.isdir(track_dir) or "_" not in dir_name:
            continue
        video_base, track_id = dir_name.rsplit("_", 1)  # "DJI_0033.MP4_7"
        label, status = by_track.get((video_base, track_id), (None, rs.STATUS_DELETED))
        cls = label_to_yolo_class(label)
        for fn in os.listdir(track_dir):
            if not fn.endswith(".txt"):
                continue
            p = os.path.join(track_dir, fn)
            try:
                with open(p) as tf:
                    line = tf.read().strip()
                if not line:
                    continue  # negative frame — no box to reclass
                parts = line.split()
                parts[0] = str(cls)
                with open(p, "w") as tf:
                    tf.write(" ".join(parts) + "\n")
            except Exception as e:
                logger.warning(f"[upload] could not relabel {p}: {e}")
        meta_path = os.path.join(track_dir, "meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                meta.update({
                    'label': None if _csv_value_is_empty(label) else str(label),
                    'review_status': status,
                    'human_checked': rs.is_human_checked(status),
                })
                with open(meta_path, "w") as f:
                    json.dump(meta, f)
            except Exception as e:
                logger.warning(f"[upload] could not stamp review status into {meta_path}: {e}")


def add_experiment_to_zip(zipf, experiment_dir, folders=UPLOAD_FOLDERS):
    """Add an experiment's upload folders to an open ZipFile, downscaling images.

    Any .jpg/.jpeg/.png is downscaled to <=1080p (see _downscale_image_bytes); everything
    else — CSVs, the YOLO frame_*.txt labels, meta.json, classes.txt — is added verbatim.
    Returns the number of files written."""
    count = 0
    for folder in folders:
        folder_path = os.path.join(experiment_dir, folder)
        if not os.path.exists(folder_path):
            logger.warning(f"[upload]   skipping missing folder: {folder}")
            continue
        for root, _, files in os.walk(folder_path):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, experiment_dir)
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    data = _downscale_image_bytes(file_path)
                    if data is not None:
                        zipf.writestr(arcname, data)
                    else:
                        zipf.write(file_path, arcname)
                else:
                    zipf.write(file_path, arcname)
                count += 1
    return count




# Small per-experiment record of upload attempts, so a dropped or interrupted upload
# can be retried (offered at the next launch) and an unchanged experiment is not
# re-sent by auto-upload. Lives in the experiment folder; never uploaded itself.
UPLOAD_STATE_FILE = "upload_state.json"
UPLOAD_TIMEOUT_S = (15, 600)  # (connect, read) seconds for one POST
UPLOAD_MAX_ATTEMPTS = 4
UPLOAD_BACKOFF_BASE_S = 2.0  # 2s, 4s, 8s (+ up to 1s jitter) between attempts


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_upload_state(experiment_dir):
    try:
        with open(os.path.join(experiment_dir, UPLOAD_STATE_FILE), "r", encoding="utf-8") as fh:
            state = json.load(fh)
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def write_upload_state(experiment_dir, **fields):
    """Merge `fields` into the experiment's upload_state.json (atomic replace)."""
    state = read_upload_state(experiment_dir)
    state.update(fields)
    path = os.path.join(experiment_dir, UPLOAD_STATE_FILE)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)
        os.replace(tmp, path)
    except OSError as e:
        logger.warning(f"[upload] could not write {path}: {e}")
    return state


def experiment_fingerprint(experiment_dir, folders=UPLOAD_FOLDERS):
    """sha256 over the relative path and content of every file that gets uploaded."""
    h = hashlib.sha256()
    for folder in folders:
        folder_path = os.path.join(experiment_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        for root, dirs, files in os.walk(folder_path):
            dirs.sort()
            for name in sorted(files):
                file_path = os.path.join(root, name)
                h.update(os.path.relpath(file_path, experiment_dir).encode("utf-8", "replace"))
                h.update(b"\0")
                try:
                    with open(file_path, "rb") as fh:
                        for chunk in iter(lambda: fh.read(1 << 20), b""):
                            h.update(chunk)
                except OSError:
                    h.update(b"<unreadable>")
                h.update(b"\0")
    return h.hexdigest()


def pending_upload_experiments():
    """Experiments whose last requested upload did not complete."""
    pending = []
    root = get_results_dir()
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return pending
    for name in names:
        exp = os.path.join(root, name)
        if os.path.isfile(os.path.join(exp, UPLOAD_STATE_FILE)):
            if read_upload_state(exp).get("status") in ("uploading", "failed"):
                pending.append(exp)
    return pending


def upload_experiment(api_url, experiment_dir, status_cb=None, skip_if_unchanged=False,
                      sleep=time.sleep):
    """Zip one experiment to a temp file and POST it, with a timeout and retries.

    Retries connection errors, timeouts, 408/429 and 5xx with exponential backoff;
    other 4xx fail at once. Records every outcome in upload_state.json.
    Returns (success, message).
    NOTE: still one request per experiment to the Cloud Function, so its request-size
    limit applies. Chunked/resumable uploads need signed GCS resumable-upload URLs
    from the backend (follow-up)."""
    experiment_dir = str(experiment_dir)
    name = Path(experiment_dir).name
    zip_name = f"{name}.zip"

    def status(msg):
        logger.info(f"[upload] {msg}")
        if status_cb:
            status_cb(msg)

    tmp_path = None
    try:
        status(f"Preparing {name}…")
        # Bake the reviewer's corrected labels into the YOLO class column first.
        refresh_yolo_labels_from_csv(experiment_dir)
        fingerprint = experiment_fingerprint(experiment_dir)
        prev = read_upload_state(experiment_dir)
        if (skip_if_unchanged and prev.get("status") == "uploaded"
                and prev.get("fingerprint") == fingerprint):
            status(f"{name}: already uploaded, no changes since")
            return True, "Already uploaded (no changes since the last upload)"
        attempts_total = int(prev.get("attempts", 0) or 0)
        write_upload_state(experiment_dir, status="uploading", fingerprint=fingerprint,
                           requested_at=_utc_now_iso(), last_error="")

        # Zip to a temp file rather than memory, so a retry re-sends without re-zipping.
        fd, tmp_path = tempfile.mkstemp(prefix=f"sharkeye_{name}_", suffix=".zip")
        with os.fdopen(fd, "wb") as fh, zipfile.ZipFile(fh, "w") as zipf:
            # 'shark_frames' = every sampled frame per shark + YOLO labels; images
            # are downscaled to <=1080p to keep the upload under the size limit.
            file_count = add_experiment_to_zip(zipf, experiment_dir)
        zip_size = os.path.getsize(tmp_path)
        logger.info(f"[upload] {zip_name}: {file_count} file(s), {zip_size / 1024:.1f} KB; POST -> {api_url}")

        last_error = ""
        attempt = 0
        for attempt in range(1, UPLOAD_MAX_ATTEMPTS + 1):
            status(f"Uploading {name} ({zip_size / 1e6:.1f} MB), attempt {attempt}/{UPLOAD_MAX_ATTEMPTS}…")
            attempts_total += 1
            retryable = False
            try:
                with open(tmp_path, "rb") as fh:
                    response = requests.post(api_url, files={"file": (zip_name, fh, "application/zip")},
                                             timeout=UPLOAD_TIMEOUT_S)
                if response.status_code < 400:
                    logger.info(f"[upload] {zip_name}: SUCCESS (HTTP {response.status_code})")
                    write_upload_state(experiment_dir, status="uploaded", uploaded_at=_utc_now_iso(),
                                       attempts=attempts_total, last_error="", zip_bytes=zip_size)
                    return True, "Folder uploaded successfully"
                last_error = f"HTTP {response.status_code}"
                if response.status_code == 413:
                    last_error += " (experiment is larger than the upload endpoint accepts)"
                retryable = response.status_code in (408, 429) or response.status_code >= 500
            except (requests.ConnectionError, requests.Timeout) as e:
                last_error = f"{type(e).__name__}: {e}"
                retryable = True
            except requests.RequestException as e:
                last_error = f"{type(e).__name__}: {e}"
            logger.error(f"[upload] {zip_name}: attempt {attempt} failed: {last_error}")
            write_upload_state(experiment_dir, status="failed", attempts=attempts_total,
                               last_attempt_at=_utc_now_iso(), last_error=last_error)
            if not retryable or attempt == UPLOAD_MAX_ATTEMPTS:
                break
            delay = UPLOAD_BACKOFF_BASE_S * (2 ** (attempt - 1)) + random.uniform(0, 1)
            status(f"{name}: {last_error}; retrying in {delay:.0f}s…")
            sleep(delay)
        return False, f"Upload failed after {attempt} attempt(s): {last_error}"
    except Exception as e:
        logger.exception(f"[upload] {zip_name}: FAILED (unexpected error)")
        write_upload_state(experiment_dir, status="failed", last_attempt_at=_utc_now_iso(),
                           last_error=str(e))
        return False, f"An unexpected error occurred: {e}"
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def upload_batch(api_url, experiment_dirs, status_cb=None, skip_if_unchanged=False,
                 upload=upload_experiment):
    """Upload experiments one after another (blocking; run it off the GUI thread).

    Returns {experiment_dir: (success, message)}. ``upload`` is ``upload_experiment``
    or a stand-in with its signature, for tests."""
    results = {}
    for exp in experiment_dirs:
        results[exp] = upload(api_url, exp, status_cb=status_cb,
                              skip_if_unchanged=skip_if_unchanged)
    ok = sum(1 for success, _ in results.values() if success)
    logger.info(f"[upload] batch complete: {ok} succeeded, {len(results) - ok} failed")
    return results
