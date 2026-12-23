import multiprocessing
# In a PyInstaller-frozen app, multiprocessing helper subprocesses (e.g. the
# resource_tracker) re-launch this executable with interpreter flags + `-c "..."`.
# PyInstaller overloads freeze_support() to detect those helpers, run them, and exit.
# It MUST be called before argparse/Qt see the helper's arguments — and placing it
# above the torch/Qt imports also keeps the helper child lightweight.
if __name__ == "__main__":
    multiprocessing.freeze_support()
import sys
import os
if __name__ == "__main__":
    # Native crashes (e.g. in the Apple GPU backend) leave a Python stack in
    # <user data dir>/logs/crash.log. Enabled before the heavy imports below.
    import log_config as _early_log_config
    _early_log_config.enable_crash_log()
    if "--probe-mps" in sys.argv[1:]:
        # The Apple GPU startup check re-launches this (frozen) executable with this
        # flag: run the check in this short-lived process, without Qt, and exit.
        import mps_probe
        sys.exit(mps_probe.main())
import argparse
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
                             QPushButton, QFileDialog, QListWidget, QLabel, QComboBox,
                             QProgressBar, QStackedWidget, QSizePolicy, QMessageBox, QDialog, QLayout,
                             QTableWidget, QTableWidgetItem, QDialogButtonBox, QLineEdit,
                             QFormLayout, QHeaderView, QCheckBox, QColorDialog,
                             QSlider, QSplitter)
from PyQt6.QtCore import (Qt, QThread, pyqtSignal, QTimer, QDateTime, QObject, QByteArray, QRunnable,
                          QThreadPool, qInstallMessageHandler, QUrl)
from PyQt6.QtGui import (QImage, QPixmap, QColor, QIcon, QDoubleValidator, QPainter, QPalette,
                         QDesktopServices, QShortcut, QKeySequence)
from PyQt6.QtSvgWidgets import QSvgWidget

import cv2
import torch
from ultralytics import YOLO
from datetime import datetime, timezone
import numpy as np
from utility import (
    resource_path,
    get_results_dir,
    select_torch_device,
    get_device_choice,
    resolve_help_guide_path,
    GPU_LOCK,
)
from log_config import get_logger, install_crash_handlers

logger = get_logger("sharkeye.app")
from help_docs_window import HelpDocsWindow
from report_problem import ReportProblemDialog
from frame_line_editor import FrameLineEditorWidget
from tutorial import (
    count_tracks_in_experiment_dir,
    maybe_show_tutorial,
    sample_results_path,
    setup_tutorial_tooltips,
    start_guided_tour,
)
import signal
import json
import zipfile
import shutil
import tempfile
import threading
import io
import time
from pathlib import Path
from segmentation.segmentation_model import (
    find_pixel_length,
    release_sam_model,
    get_sam_predictor,
)

# Windowed (console=False) PyInstaller builds set stdout/stderr to None on Windows.
# tqdm.write/print then raise AttributeError ('NoneType' has no attribute 'write').
def _ensure_stdio():
    if sys.stdout is None or sys.stderr is None:
        try:
            log_path = os.path.join(tempfile.gettempdir(), "sharkeye_console.log")
            log_fh = open(log_path, "a", encoding="utf-8", buffering=1)
        except Exception:
            log_fh = io.StringIO()
        if sys.stdout is None:
            sys.stdout = log_fh
        if sys.stderr is None:
            sys.stderr = log_fh

_ensure_stdio()

# Add these constants for length calculation
# Length calibration + CustomTracker now live in the shared `tracking` module so the GUI,
# the mass_prediction batch, and the headless_prediction CLI share ONE implementation
# (previously duplicated and drifted). Re-exported into this namespace so existing
# references (CustomTracker, GSD, ORIGINAL_WIDTH, ...) keep working unchanged.
from tracking import (
    CustomTracker, calculate_gsd, GSD, calculate_shark_length, calculate_bbox_area,
    calculate_adjusted_shark_length, DRONE_ALTITUDE_M, SENSOR_WIDTH_MM, FOCAL_LENGTH_MM,
    MODEL_WIDTH, MODEL_HEIGHT, ORIGINAL_WIDTH, ORIGINAL_HEIGHT, ASPECT_RATIO,
    DEFAULT_DRONE_SETTINGS, resolve_fov_radians,
)

# Use a constant for the model path
# Bundled/dev copy if present, else the per-user download location (weights_manager).
import weights_manager
MODEL_PATH = weights_manager.detector_path()

# Per-track review status + model/app provenance (detection_results CSV schema 2).
import review_status as rs


# Preview downscaling (the detection loop itself is sharkeye.pipeline.inference).
from frame_sampling import downscale_for_preview

# Theming: colors, icon tints, and reusable style snippets live in theme.py so styling
# decisions stay in one place and adapt to the OS light/dark palette.
from theme import (
    apply_theme,
    banner_icon,
    banner_surface_style,
    colored_svg_icon,
    colored_svg_icon_fit,
    theme_icon_color,
    warning_text_color,
    BANNER_BUTTON,
    FLAT_ICON_BUTTON,
)

# Pure helpers that used to live in this file (audit Part B, refactor step 1). They are
# re-exported here so every existing caller (and `sharkeye_app.<name>`) is unchanged.
from sharkeye.formatting import format_time, _csv_value_is_empty, _strip_status_emoji
from sharkeye.domain.labels import DEFAULT_DETECTION_LABELS, YOLO_CLASS_NAMES, label_to_yolo_class
from sharkeye.domain.drones import add_drone_to_settings
from sharkeye.storage.experiment import (
    validate_experiment_folder, validate_experiment_date, format_experiment_date,
    get_experiment_video_names, add_experiment_info, EXPERIMENT_NOTE_FILENAME,
    get_experiment_note_path, default_experiment_note, read_experiment_note,
    write_experiment_note, build_experiment_display_name, _remove_partial_video_outputs,
)
# Experiment IO (refactor step 4): every detection-CSV / deleted_tracks / note read and
# write goes through ExperimentStore; the GUI keeps the dialogs.
from sharkeye.storage.experiment import (
    ExperimentStore, detection_results_dir, LABEL_MISSING_CSV, LABEL_MISSING_COLUMNS,
    LABEL_TRACK_NOT_FOUND,
)


def experiment_store():
    """An ExperimentStore over the current results folder (resolved on each call)."""
    return ExperimentStore(get_results_dir())
from sharkeye.storage.experiment import write_detections_csv as _store_write_detections_csv
from sharkeye.services.upload import (
    UPLOAD_FOLDERS, UPLOAD_IMAGE_MAX_W, UPLOAD_IMAGE_MAX_H, UPLOAD_API_URL, UPLOAD_STATE_FILE,
    UPLOAD_TIMEOUT_S, UPLOAD_MAX_ATTEMPTS, UPLOAD_BACKOFF_BASE_S, _downscale_image_bytes,
    refresh_yolo_labels_from_csv, add_experiment_to_zip, _utc_now_iso, read_upload_state,
    write_upload_state, experiment_fingerprint, pending_upload_experiments, upload_experiment,
)


# Settings: one key/default table and typed access (refactor step 2). DEFAULT_DRONE_SETTINGS
# lives in sharkeye.domain.drones (re-exported by `tracking`) so the GUI and the headless
# CLIs resolve the same per-video FOV.
from sharkeye.config import (UPDATE_ENDPOINT, PLAYBACK_SPEEDS, DEFAULT_PLAYBACK_SPEED,
                             DEFAULT_ANNOTATION_COLOR)
from sharkeye.domain.drones import parse_resolution_key
from sharkeye.settings import (AppSettings, Key, ensure_app_settings, get_drone_settings_dict,
                               get_detection_labels, save_detection_labels)


def write_detections_csv(tracks, output_dir, tracker=None, *, video_path, flight_location,
                         drone_type, altitude):
    """The detection CSV writer with this module's current MODEL_PATH and build info."""
    return _store_write_detections_csv(
        tracks, output_dir, tracker, video_path=video_path, flight_location=flight_location,
        drone_type=drone_type, altitude=altitude, model_path=MODEL_PATH,
        build_info=get_build_info())


# The detection loop and the headless batch (refactor step 6): one Qt-free pipeline.
from sharkeye.pipeline.inference import (run_video, draw_bounding_boxes as _draw_bounding_boxes,
                                         extract_postproc_payload)
from sharkeye.pipeline.postprocess import segment_tracks
from sharkeye.pipeline import batch as _batch
from sharkeye.pipeline.batch import get_video_length, find_videos, write_output_csv




# UPDATE_ENDPOINT (sharkeye.config) is the Cloud Function that serves version checks +
# build downloads (same endpoint the model download uses). `?request=check_version`
# compares commits; `?request=check_docs` syncs help docs in-app; the default request
# (`?user_os=<os>`) redirects to a signed URL for the latest build.


# get_build_info lives in sharkeye.build_info (Qt-free; the headless batch needs it too).
from sharkeye.build_info import get_build_info

# calculate_gsd / GSD / calculate_shark_length / calculate_bbox_area /
# calculate_adjusted_shark_length now live in `tracking` (imported near the top of this
# file) so the GUI, mass_prediction, and headless CLI share one length calibration.

_libav_check_done = False


def warn_on_libav_collision():
    """Best-effort: warn once if OpenCV and PyAV bundle mismatched libav builds.

    cv2 and PyAV each ship their own ``libav*`` dylibs; when their major versions differ,
    duplicate native symbols can cause crashes — the ``objc[...] implemented in both`` lines
    at startup are exactly this condition. Benign in dev, a real hazard in the frozen build
    (a native abort leaves nothing but a crash code). This records the mismatch in the log
    instead of leaving it buried in objc noise. Idempotent; never raises.
    """
    global _libav_check_done
    if _libav_check_done:
        return
    _libav_check_done = True
    try:
        import re
        import av
        av_ver = av.library_versions.get('libavcodec')
        av_major = av_ver[0] if isinstance(av_ver, (tuple, list)) else None
        m = re.search(r'avcodec[^0-9]*([0-9]+)\.', cv2.getBuildInformation())
        cv_major = int(m.group(1)) if m else None
        if av_major and cv_major and av_major != cv_major:
            logger.warning("[env] OpenCV (libavcodec %s) and PyAV (libavcodec %s) bundle different "
                           "libav builds; duplicate native symbols can crash the frozen build. "
                           "Consider excluding one libav copy in SharkEye.spec.", cv_major, av_major)
    except Exception:
        pass  # a diagnostic check must never break startup

# UI leaf classes (refactor step 5) live in sharkeye.ui; re-exported here unchanged.
from sharkeye.ui.widgets import SwitchControl, TrackingComboBox
from sharkeye.ui.settings.common import settings_action_row
from sharkeye.ui.settings.dialog import SettingsDialog
from sharkeye.ui.settings.drones import DroneSettingsPage, EditDroneDialog, NewDroneDialog
from sharkeye.ui.settings.experiments import HistoricalExperimentsPage, CloudUploadPage
from sharkeye.ui.settings.pages import (ConfidencePage, PlaybackSettingsPage, ProcessingDevicePage,
                                        DetectionLabelsPage, AccessibilityPage,
                                        render_annotation_preview, PREVIEW_RENDER_WIDTH,
                                        PREVIEW_RENDER_HEIGHT, PREVIEW_DISPLAY_WIDTH,
                                        PREVIEW_DISPLAY_HEIGHT)
from sharkeye.ui.upload import _ACTIVE_UPLOAD_JOBS, UploadJob, start_background_upload
# Services off the GUI thread (refactor step 7): Qt-free calls run by BackgroundTask;
# QThreads are stopped with a bounded wait (retire_thread), never an unbounded wait().
from sharkeye.services.updates import check_version, sync_help_docs as _sync_help_docs
from sharkeye.ui.background import BackgroundTask, retire_thread
from sharkeye.ui.frame_player import FramePlayer
# The screens (refactor step 8): each page is its own class under sharkeye.ui.pages.
from sharkeye.ui.pages.review import ReviewPage
from sharkeye.ui.pages.processing import ProcessingController, ProcessingServices, ProgressDialog
from sharkeye.ui.pages.home import (HomePage, VideoQueueTable, DraggableListWidget, PRIMARY_BUTTON,
                                    ADD_DRONE_ITEM_TEXT, ADD_DRONE_SENTINEL)


# get_annotation_settings is shared with the review page (sharkeye.ui.pages.common).
from sharkeye.ui.pages.common import get_annotation_settings


def _downscale_frame_to_fit(frame, max_w, max_h):
    """Resize ``frame`` down to fit within ``(max_w, max_h)`` keeping aspect; return it
    unchanged if already within bounds.

    INTER_LINEAR, not INTER_AREA: on a real 5.3K drone frame the whole "resize + write a
    1080p JPG" costs ~10ms with LINEAR vs ~34ms with AREA (and ~58ms writing the full-res
    JPG). These are the training/upload frames feeding a 640-input model, so 1080p LINEAR
    is far more resolution than needed and the aliasing difference is irrelevant."""
    h, w = frame.shape[:2]
    if w <= max_w and h <= max_h:
        return frame
    scale = min(max_w / w, max_h / h)
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_LINEAR)


def encode_track_clips(payload, output_dir, video_name, annotation_color,
                       box_thickness, text_thickness, text_scale, fps=10):
    """Persist per-track review/upload artifacts from a self-contained payload.

    For each track this writes three things, all from the same in-memory frames:
      * tracking_gifs/<video_name>_<key>.mp4 — a RAW clip (no baked bounding box). The
        review player (FramePlayer) draws the box as a live, toggleable/recolorable
        overlay from the sidecar below, so it must not be burned into the pixels.
      * shark_frames/<video_name>_<key>/frame_<NNNN>.jpg — every sampled frame of the
        shark at full resolution, for upload ("every frame per shark").
      * shark_frames/<video_name>_<key>/frame_<NNNN>.txt — a YOLO label per frame
        (class cx cy w h, normalized), parallel to the JPG sequence. Class is 0 (shark)
        here; the reviewer's corrected label is baked in at upload time (see
        refresh_yolo_labels_from_csv). This is the upload / retraining annotation.
      * shark_frames/<video_name>_<key>/meta.json — the per-frame metadata YOLO can't
        carry (confidence, length, timestamp) plus the length-source (longest) frame
        index. Drives the review overlay's confidence / length-source display.

    MP4 encoding via cv2.VideoWriter is C-level and releases the GIL, so it doesn't
    starve the concurrent inference thread. `payload` maps track key -> {'frames',
    'positions', 'lengths', 'confidences', 'timestamps', 'longest_timestamp'}; the
    payload owns its own frame buffers (no shared state with the UI's track dicts).
    The `annotation_*` args are retained for signature stability but no longer used to
    draw — the box is an overlay now, not baked in.
    """
    clips_dir = os.path.join(output_dir, "tracking_gifs")
    os.makedirs(clips_dir, exist_ok=True)
    frames_root = os.path.join(output_dir, "shark_frames")
    os.makedirs(frames_root, exist_ok=True)
    # Class-name manifest for the YOLO dataset rooted at shark_frames/.
    with open(os.path.join(frames_root, "classes.txt"), "w") as f:
        f.write("\n".join(YOLO_CLASS_NAMES) + "\n")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for key, track in payload.items():
        positions = track.get('positions') or []
        frames = track.get('frames') or []
        confidences = track.get('confidences') or []
        lengths = track.get('lengths') or []
        timestamps = track.get('timestamps') or []
        longest_ts = track.get('longest_timestamp')

        writer = None
        frame_size = None   # the CLIP/JPG/meta size (downscaled to <=1080p)
        orig_size = None    # the source frame size, for normalizing box coords
        clip_path = os.path.join(clips_dir, f"{video_name}_{key}.mp4")
        track_frames_dir = os.path.join(frames_root, f"{video_name}_{key}")
        os.makedirs(track_frames_dir, exist_ok=True)

        meta_frames = []      # per-frame metadata (aligned with the clip/JPGs/.txt files)
        longest_index = None  # which written frame is the length-source frame
        seq = 0
        try:
            for frame_idx, frame in enumerate(frames):
                if frame is None:
                    continue

                if writer is None:
                    # Box coords are in SOURCE pixels; the buffered frames may already
                    # be downscaled (tracking.TRACK_BUFFER_MAX_W), so prefer the
                    # recorded source size over the frame's own shape.
                    oh, ow = frame.shape[:2]
                    orig_size = tuple(track.get('source_size') or (ow, oh))
                    # The clip + per-frame JPGs are written at <=1080p: the review player
                    # decodes the whole clip on the UI thread (5.3K was slow to load) and
                    # the uploader downscales to 1080p anyway. Writing full 5.3K here was
                    # the dominant cost of this background stage (~58ms JPG + ~38ms MP4 per
                    # frame vs ~10ms + a few ms at 1080p). meta.json records the CLIP dims,
                    # so the review overlay maps the normalized boxes onto it correctly.
                    cw, ch = _downscale_frame_to_fit(frame, UPLOAD_IMAGE_MAX_W,
                                                     UPLOAD_IMAGE_MAX_H).shape[1::-1]
                    frame_size = (cw, ch)
                    writer = cv2.VideoWriter(clip_path, fourcc, fps, frame_size)
                    if not writer.isOpened():
                        logger.error(f"Could not open video writer for {clip_path}; skipping track {key}")
                        writer = None
                        break

                # One downscale serves both the clip and the JPG.
                small = _downscale_frame_to_fit(frame, UPLOAD_IMAGE_MAX_W, UPLOAD_IMAGE_MAX_H)
                if (small.shape[1], small.shape[0]) != frame_size:
                    small = cv2.resize(small, frame_size)   # guard a stray odd-sized frame
                writer.write(small)
                cv2.imwrite(os.path.join(track_frames_dir, f"frame_{seq:04d}.jpg"), small)

                pos = positions[frame_idx] if frame_idx < len(positions) else None
                conf = confidences[frame_idx] if frame_idx < len(confidences) else None
                length = lengths[frame_idx] if frame_idx < len(lengths) else None
                t_ms = timestamps[frame_idx] if frame_idx < len(timestamps) else None

                # YOLO label, parallel to frame_<seq>.jpg. Normalized by the ORIGINAL
                # source dims (pos is in source pixels); normalized coords are scale-free,
                # so they map correctly onto the downscaled JPG/clip and survive the upload
                # downscale. Class is 0 (shark) now; refresh_yolo_labels_from_csv() rewrites
                # it from the reviewer's corrected label. An empty file = a negative frame.
                label_path = os.path.join(track_frames_dir, f"frame_{seq:04d}.txt")
                if pos is not None and orig_size:
                    x, y, w, h = pos
                    ow, oh = orig_size
                    with open(label_path, "w") as lf:
                        lf.write(f"0 {x / ow:.6f} {y / oh:.6f} {w / ow:.6f} {h / oh:.6f}\n")
                else:
                    open(label_path, "w").close()

                meta_frames.append(None if pos is None else {
                    'conf': (float(conf) if conf is not None else None),
                    'length': (float(length) if length is not None else None),
                    't_ms': (float(t_ms) if t_ms is not None else None),
                })

                if (longest_index is None and longest_ts is not None
                        and t_ms is not None and abs(t_ms - longest_ts) < 1e-6):
                    longest_index = seq
                seq += 1

            if writer is not None:
                writer.release()
                logger.info(f"Saved clip: {clip_path}")

            meta = {
                'video': video_name, 'track_id': key, 'fps': fps,
                # The .txt coords are normalized; these are the CLIP/JPG dims (<=1080p) the
                # review overlay multiplies them by to map boxes onto the clip it plays.
                'frame_width': (frame_size[0] if frame_size else None),
                'frame_height': (frame_size[1] if frame_size else None),
                'longest_index': longest_index,
                'class_names': YOLO_CLASS_NAMES,
                'frames': meta_frames,
            }
            with open(os.path.join(track_frames_dir, "meta.json"), 'w') as f:
                json.dump(meta, f)
            logger.info(f"[frames] saved {seq} frame(s) + YOLO labels -> {track_frames_dir}")
        except Exception as e:
            logger.error(f"Clip/frame export failed for track {key}: {e}")
        finally:
            # Free the frame buffers as we go
            track['frames'] = None


def export_training_frames_locally(payload, video_stem, annotation_format="yolo"):
    """Bundle per-track frames + annotations into a training zip under the results dir.

    Extracted from the old `VideoProcessingWorker.upload_frames_for_training` (local
    export path) so it can run off the worker/UI thread. Operates on the self-contained
    post-processing payload (track key -> {'frames', 'positions', ...}), so it shares no
    mutable state with the tracks handed to the UI.
    """
    fmt = (annotation_format or "yolo").strip().lower()
    if fmt not in ("coco", "yolo"):
        logger.warning(f"Unsupported annotation_format {annotation_format!r}; skipping training export")
        return

    # Same class scheme as the shark_frames YOLO labels (Shark->0, Kelp->1, else->2).
    category_names = list(YOLO_CLASS_NAMES)
    num_classes = len(category_names)

    coco = {
        "licenses": [{"name": "", "id": 0, "url": ""}],
        "info": {"contributor": "", "date_created": "", "description": "",
                 "url": "", "version": "", "year": ""},
        "categories": [{"id": i + 1, "name": name, "supercategory": ""}
                       for i, name in enumerate(category_names)],
        "images": [],
        "annotations": [],
    }
    image_id = 1
    annotation_id = 1
    buffer = io.BytesIO()
    yolo_data_dir = "obj_train_data"
    yolo_train_paths = []

    try:
        with zipfile.ZipFile(buffer, "w") as zipf:
            for track_id, track in payload.items():
                positions = track.get("positions")
                frames = track.get("frames")
                if positions is None or frames is None:
                    continue
                source_size = track.get("source_size")

                for frame_idx, (pos, frame) in enumerate(zip(positions, frames)):
                    x, y, w, h = pos
                    if frame is None:
                        continue
                    try:
                        height, width = frame.shape[:2]
                    except Exception:
                        continue
                    # Positions are in source pixels; the buffered frame may be a
                    # downscaled copy. Map the box onto the frame actually written.
                    if source_size and tuple(source_size) != (width, height):
                        sx, sy = width / source_size[0], height / source_size[1]
                        x, y, w, h = x * sx, y * sy, w * sx, h * sy

                    x_min = max(0, int(x - w / 2))
                    y_min = max(0, int(y - h / 2))
                    box_w = int(w)
                    box_h = int(h)
                    if x_min >= width or y_min >= height:
                        continue
                    box_w = min(box_w, width - x_min)
                    box_h = min(box_h, height - y_min)
                    if box_w <= 0 or box_h <= 0:
                        continue

                    image_basename = f"{video_stem}_track{track_id}_frame{frame_idx:04d}"
                    success, encoded = cv2.imencode(".jpg", frame)
                    if not success:
                        continue

                    if fmt == "yolo":
                        image_path_in_zip = os.path.join(yolo_data_dir, image_basename + ".jpg")
                        label_path_in_zip = os.path.join(yolo_data_dir, image_basename + ".txt")
                        zipf.writestr(image_path_in_zip, encoded.tobytes())
                        yolo_train_paths.append(image_path_in_zip)
                        cx_norm = x / width
                        cy_norm = y / height
                        rw = w / width
                        rh = h / height
                        zipf.writestr(label_path_in_zip,
                                      f"0 {cx_norm:.6f} {cy_norm:.6f} {rw:.6f} {rh:.6f}\n")
                    else:
                        image_filename = image_basename + ".jpg"
                        zipf.writestr(os.path.join("images", image_filename), encoded.tobytes())
                        coco["images"].append({
                            "id": image_id, "width": int(width), "height": int(height),
                            "file_name": image_filename, "license": 0, "flickr_url": "",
                            "coco_url": "", "date_captured": 0,
                        })
                        coco["annotations"].append({
                            "id": annotation_id, "image_id": image_id, "category_id": 1,
                            "segmentation": [], "area": float(box_w * box_h),
                            "bbox": [float(x_min), float(y_min), float(box_w), float(box_h)],
                            "iscrowd": 0,
                            "attributes": {"occluded": False, "rotation": 0.0,
                                           "track_id": track_id, "keyframe": True},
                        })
                        image_id += 1
                        annotation_id += 1

            if fmt == "coco":
                zipf.writestr("instances_default.json", json.dumps(coco))
            else:
                zipf.writestr("train.txt", "\n".join(yolo_train_paths) + ("\n" if yolo_train_paths else ""))
                zipf.writestr("obj.names", "\n".join(category_names) + "\n")
                zipf.writestr("obj.data", f"classes = {num_classes}\nnames = obj.names\ntrain = train.txt\n")

        export_dir = get_results_dir()
        os.makedirs(export_dir, exist_ok=True)
        export_path = os.path.join(export_dir, f"{video_stem}_training_frames.zip")
        with open(export_path, "wb") as f:
            f.write(buffer.getvalue())
        logger.info(f"Training frames zip saved to {export_path}")
    except Exception as e:
        logger.error(f"Training frame export failed: {e}")


# Segmentation progress preview. Only small (<= SEG_PREVIEW_MAX_DIM) owned QImages
# cross the thread boundary; the full-res best frame never leaves the job.
SEG_PREVIEW_MAX_DIM = 960
SEG_MASK_BGR = (255, 144, 30)  # same blue as draw_mask's (30,144,255) RGB overlay


def _bgr_to_owned_qimage(bgr):
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


SEG_INSET_FRACTION = 0.45  # zoom inset height as a fraction of the preview height


def make_seg_preview(frame, bbox, color_bgr):
    """Small copies of the SAM frame for the progress preview: the whole frame
    downscaled, plus a zoomed crop around the prompt box (a shark is a few pixels
    wide in a downscaled 4K frame). ``bbox`` is (center x, center y, w, h) in frame
    pixels. Holds no reference to ``frame``."""
    small = downscale_for_preview(frame, SEG_PREVIEW_MAX_DIM)
    if small is frame:
        small = frame.copy()
    fh, fw = frame.shape[:2]
    x, y, w, h = (float(v) for v in bbox)
    side = max(64.0, 2.5 * max(w, h))
    x0 = int(max(0, min(fw - side, x - side / 2)))
    y0 = int(max(0, min(fh - side, y - side / 2)))
    x1, y1 = int(min(fw, x0 + side)), int(min(fh, y0 + side))
    inset = max(48, int(small.shape[0] * SEG_INSET_FRACTION))
    crop = cv2.resize(frame[y0:y1, x0:x1], (inset, inset), interpolation=cv2.INTER_AREA)
    return {'small': small, 'scale': small.shape[1] / fw, 'crop': crop,
            'crop_rect': (x0, y0, x1, y1), 'bbox': (x, y, w, h),
            'color': tuple(int(c) for c in color_bgr)}


def _blend_mask(img, mask_small):
    out = img.copy()
    color = np.array(SEG_MASK_BGR, dtype=np.float32)
    out[mask_small] = (out[mask_small].astype(np.float32) * 0.45 + color * 0.55).astype(np.uint8)
    return out


def render_seg_preview(prep, mask=None):
    """Compose the preview (BGR): downscaled frame + box, zoom inset top-right, and
    the SAM mask blended on both when ``mask`` (frame-sized) is given."""
    small, crop = prep['small'], prep['crop']
    x, y, w, h = prep['bbox']
    x0, y0, x1, y1 = prep['crop_rect']
    if mask is not None:
        m = np.squeeze(mask).astype(np.uint8)
        sh, sw = small.shape[:2]
        small = _blend_mask(small, cv2.resize(m, (sw, sh), interpolation=cv2.INTER_NEAREST).astype(bool))
        crop = _blend_mask(crop, cv2.resize(m[y0:y1, x0:x1], crop.shape[1::-1],
                                            interpolation=cv2.INTER_NEAREST).astype(bool))
    else:
        small, crop = small.copy(), crop.copy()
    s = prep['scale']
    cv2.rectangle(small, (int((x - w / 2) * s), int((y - h / 2) * s)),
                  (int((x + w / 2) * s), int((y + h / 2) * s)), prep['color'], 2)
    cs = crop.shape[1] / max(1, x1 - x0)
    cv2.rectangle(crop, (int((x - w / 2 - x0) * cs), int((y - h / 2 - y0) * cs)),
                  (int((x + w / 2 - x0) * cs), int((y + h / 2 - y0) * cs)), prep['color'], 2)
    ch, cw = crop.shape[:2]
    pad = 8
    if ch + 2 * pad < small.shape[0] and cw + 2 * pad < small.shape[1]:
        top, left = pad, small.shape[1] - cw - pad
        cv2.rectangle(small, (left - 2, top - 2), (left + cw + 1, top + ch + 1), (255, 255, 255), 2)
        small[top:top + ch, left:left + cw] = crop
    return small


class PostProcessSignals(QObject):
    """Lives on the GUI thread; PostProcessJob emits through it (queued delivery).
    ``progress`` carries a dict: video, video_index, video_count, phase
    ('segment' | 'measured' | 'csv' | 'export' | 'clips' | 'done'), step, total,
    text and, for the per-track phases, a small owned QImage under 'image'."""
    progress = pyqtSignal(object)


class PostProcessJob(QRunnable):
    """Runs the per-video post-processing (SAM + CSV, training-frame export, MP4 clip
    encoding) on a background thread pool so the next video's inference isn't blocked."""

    def __init__(self, payload, output_dir, video_name, annotation_color,
                 box_thickness, text_thickness, text_scale, seg_ctx=None,
                 progress_signals=None, video_index=1, video_count=1):
        super().__init__()
        self.payload = payload
        self.seg_ctx = seg_ctx
        self.progress_signals = progress_signals
        self.video_index = video_index
        self.video_count = video_count
        self._step = 0
        self._total = 0
        self.output_dir = output_dir
        self.video_name = video_name
        self.annotation_color = annotation_color
        self.box_thickness = box_thickness
        self.text_thickness = text_thickness
        self.text_scale = text_scale

    def _emit(self, phase, text, image=None, **extra):
        """Report progress to the GUI. Never raises: progress is a courtesy."""
        if self.progress_signals is None:
            return
        try:
            info = {'video': self.video_name, 'video_index': self.video_index,
                    'video_count': self.video_count, 'phase': phase,
                    'step': self._step, 'total': self._total, 'text': text,
                    'image': image}
            info.update(extra)
            self.progress_signals.progress.emit(info)
        except Exception as e:
            logger.warning(f"[postproc] progress emit failed: {e}")

    def _video_suffix(self):
        return f"video {self.video_index} of {self.video_count}"

    def run(self):
        video_stem = Path(self.video_name).stem
        t_export = t_clip = -1.0
        t_seg = t_csv = 0.0
        # Steps: one per track (SAM + measurement), the CSV, the export, the clips.
        n_tracks = len(self.seg_ctx['tracks']) if self.seg_ctx is not None else 0
        self._total = n_tracks + (1 if self.seg_ctx is not None else 0) + 2
        self._step = 0
        if self.seg_ctx is not None:
            t_seg, t_csv = self._segment_and_write_csv()
        try:
            self._emit('export', f"Exporting training frames · {self._video_suffix()}")
            t0 = time.perf_counter()
            export_training_frames_locally(self.payload, video_stem, annotation_format="yolo")
            t_export = time.perf_counter() - t0
        except Exception as e:
            logger.error(f"Async training-frame export failed: {e}")
        self._step += 1
        try:
            self._emit('clips', f"Encoding track clips · {self._video_suffix()}")
            t0 = time.perf_counter()
            encode_track_clips(self.payload, self.output_dir, self.video_name,
                               self.annotation_color, self.box_thickness,
                               self.text_thickness, self.text_scale)
            t_clip = time.perf_counter() - t0
        except Exception as e:
            logger.error(f"Async clip encoding failed: {e}")
        self._step = self._total
        self._emit('done', f"Finished {self._video_suffix()}")
        logger.info(f"[timing] {self.video_name}: (background) segmentation={t_seg:.2f}s "
                    f"csv={t_csv:.2f}s export={t_export:.2f}s clip={t_clip:.2f}s")

    def _segment_and_write_csv(self):
        """SAM for each significant track, then the per-video CSV (which carries the
        SAM lengths). Runs here, off the inference thread, so the next video's
        inference starts at once; the GPU is shared through utility.GPU_LOCK.

        It sets each track's length on the track dicts the UI also holds. The UI
        reads them only after the post-process pool is idle (_advance_after_video),
        so there is no concurrent access. A SAM failure on one track keeps that
        track's bbox length and is logged; the CSV is still written."""
        ctx = self.seg_ctx
        tracker, tracks = ctx['tracker'], ctx['tracks']
        best_frames = ctx.pop('best_frames', {})
        t0 = time.perf_counter()
        n_tracks = len(tracks)
        fps = ctx.get('fps') or 0
        color_bgr = tuple(reversed(self.annotation_color)) if self.annotation_color else (31, 96, 255)
        state = {}

        def where(i, track):
            ts = track.get('best_timestamp', 0) or 0
            frame_txt = f" · frame {int(round(ts * fps / 1000.0))}" if fps else ""
            return f"shark {i} of {n_tracks} · {self._video_suffix()}{frame_txt}"

        def on_track_start(i, track_id, track, frame):
            preview = state['preview'] = {'prep': None, 'masked': None}
            if frame is not None and self.progress_signals is not None:
                try:
                    bbox = track.get('best_pos') or track['positions'][0]
                    preview['prep'] = make_seg_preview(frame, bbox, color_bgr)
                    self._emit('segment', f"Segmenting {where(i, track)}",
                               _bgr_to_owned_qimage(render_seg_preview(preview['prep'])),
                               track_index=i, n_tracks=n_tracks, track_id=track_id)
                except Exception as e:
                    logger.warning(f"[segmentation] preview failed for track {track_id}: {e}")

            def on_mask(mask, preview=preview):
                if preview['prep'] is not None:
                    preview['masked'] = render_seg_preview(preview['prep'], mask)
            return on_mask

        def on_track_done(i, track_id, track):
            preview = state.pop('preview')
            self._step += 1
            image = preview['masked']
            if image is None and preview['prep'] is not None:
                image = render_seg_preview(preview['prep'])
            length = track.get('longest_length')
            length_txt = f": {length:.1f} ft" if isinstance(length, (int, float)) else ""
            self._emit('measured', f"Measured {where(i, track)}{length_txt}",
                       _bgr_to_owned_qimage(image) if image is not None else None,
                       track_index=i, n_tracks=n_tracks, track_id=track_id)

        segment_tracks(tracker, tracks, best_frames, self.output_dir, ctx['video_path'],
                       on_track_start=on_track_start, on_track_done=on_track_done)
        t_seg = time.perf_counter() - t0
        self._emit('csv', f"Writing results CSV · {self._video_suffix()}")
        t0 = time.perf_counter()
        try:
            write_detections_csv(tracks, detection_results_dir(self.output_dir),
                                 tracker, **ctx['csv'])
        except Exception as e:
            logger.error(f"Writing detection CSV failed: {e}")
        self._step += 1
        return t_seg, time.perf_counter() - t0


class VideoProcessingWorker(QObject):
    progress_update = pyqtSignal(int)
    processing_complete = pyqtSignal(dict, str)
    # (video_filename, error message): the video crashed. Never reported as "0 sharks".
    processing_failed = pyqtSignal(str, str)
    # (video_filename): stopped by a cooperative cancel before results were saved.
    processing_cancelled = pyqtSignal(str)
    frame_processed = pyqtSignal(QImage)  # owned image — do not queue raw ndarray across threads
    progress_status_changed = pyqtSignal(str)  # current process summary for MainWindow.progress_status
    # (payload, output_dir, video_name, seg_ctx): async SAM + CSV + export + clip encoding
    postproc_ready = pyqtSignal(dict, str, str, object)
    video_timing_ready = pyqtSignal(dict)  # per-video phase timing for the batch summary

    def __init__(self, video_path, model, output_dir, drone_type, altitude, flight_location):
        super().__init__()
        # Read settings 
        self.settings_obj = ensure_app_settings()
        self.video_path = video_path
        self.model = model
        self.output_dir = output_dir
        self.drone_type = drone_type
        self.altitude = altitude
        self.flight_location = flight_location
        self.detection_threshold = self.settings_obj.confidence_threshold
        self.drone_settings = get_drone_settings_dict(self.settings_obj)
        
    def run(self):
        # File log for frozen builds (console=False) so inference crashes are diagnosable.
        _log_path = os.path.join(tempfile.gettempdir(), "sharkeye_infer.log")

        def _log(msg):
            try:
                with open(_log_path, "a", encoding="utf-8") as fh:
                    fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
            except Exception:
                pass

        try:
            self._run_inference(_log)
        except Exception:
            import traceback
            _log("FATAL:\n" + traceback.format_exc())
            # Also send the full traceback to the durable log so a user can retrieve
            # it after a crash without digging the temp file out of the OS temp dir.
            logger.exception("Inference worker crashed on %s",
                             os.path.basename(self.video_path))
            # Don't re-raise: an uncaught worker exception can abort the frozen
            # Qt process (BEX64 / 0xc0000409). Report a failure (not an empty success,
            # which the UI would show as "Sharks detected: 0") and let the UI move on.
            try:
                self.progress_status_changed.emit("")
                name = os.path.basename(self.video_path)
                if QThread.currentThread().isInterruptionRequested():
                    self.processing_cancelled.emit(name)
                else:
                    exc = sys.exc_info()[1]
                    self.processing_failed.emit(name, f"{type(exc).__name__}: {exc}")
            except Exception:
                pass

    def _run_inference(self, _log):
        """The detection loop is sharkeye.pipeline.inference.run_video; this adapter
        turns its callbacks into this worker's (queued) signals."""
        thread = QThread.currentThread()

        def on_tracks_ready(result):
            payload = extract_postproc_payload(result.tracks)
            seg_ctx = {
                'tracker': result.tracker,
                'tracks': result.tracks,
                'best_frames': result.best_frames,
                'video_path': self.video_path,
                'csv': self._csv_context(),
                'fps': result.sampling_stats.get('fps') or 0,
            }
            result.best_frames = None
            self.postproc_ready.emit(payload, self.output_dir, Path(self.video_path).name, seg_ctx)

        result = run_video(
            self.video_path, self.model, output_dir=self.output_dir,
            drone_type=self.drone_type, altitude=self.altitude,
            drone_settings=self.drone_settings, detection_threshold=self.detection_threshold,
            on_status=self.progress_status_changed.emit,
            on_progress=self.progress_update.emit,
            on_preview=self._emit_preview,
            should_stop=thread.isInterruptionRequested,
            on_tracks_ready=on_tracks_ready, log=_log)
        if result is None:
            self.processing_cancelled.emit(os.path.basename(self.video_path))
            return
        self.video_timing_ready.emit(result.timing)
        self.processing_finished(result.tracks)

    def _emit_preview(self, bgr):
        # Build an owned QImage on the worker thread. Queuing raw np.ndarray via
        # pyqtSignal has aborted frozen Windows builds in Qt6Core (0xc0000409).
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888).copy()
        self.frame_processed.emit(qimg)

    @staticmethod
    def _extract_postproc_payload(tracks):
        return extract_postproc_payload(tracks)

    draw_bounding_boxes = staticmethod(_draw_bounding_boxes)

    def processing_finished(self, tracks):
        self.progress_status_changed.emit("")
        self.progress_update.emit(100)
        self.processing_complete.emit(tracks, os.path.basename(self.video_path))

    def _csv_context(self):
        """The per-video values write_detections_csv needs, as plain data, so the CSV
        can be written on the post-process pool after this worker is gone."""
        return {'video_path': self.video_path, 'flight_location': self.flight_location,
                'drone_type': self.drone_type, 'altitude': self.altitude}

    def save_detections_csv(self, tracks, output_dir, tracker=None):
        write_detections_csv(tracks, output_dir, tracker, **self._csv_context())


class ModelLoader(QObject):
    """Downloads missing weights, then loads + warms up YOLO and SAM, on a background
    thread so app launch is not blocked by the download, the ~375MB SAM checkpoint
    load and one-time kernel compilation.

    Emits `finished` with the ready YOLO model, or `failed` (title, message, folder)
    when the weights cannot be downloaded or a model cannot be loaded; exactly one of
    the two is emitted. `progress` reports the download (bytes done, bytes total).
    SAM is left warmed and cached inside SamPredictorCache for the first segmentation.
    """
    finished = pyqtSignal(object)        # the loaded YOLO model
    failed = pyqtSignal(str, str, str)   # title, message, weights folder
    progress = pyqtSignal(object, object)  # done bytes, total bytes (0 = unknown)
    status = pyqtSignal(str)
    device_chosen = pyqtSignal(str, str)  # device label, reason

    def __init__(self):
        super().__init__()
        self.cancel = threading.Event()

    def _download_missing(self):
        missing = weights_manager.missing_weights()
        if not missing:
            return
        folder = weights_manager.download_dir()
        logger.info(f"Model weights missing ({', '.join(missing)}); downloading to {folder}")
        self.status.emit("Downloading model weights…")
        last = [0.0]

        def on_progress(done, total, _name):
            now = time.monotonic()
            if now - last[0] >= 0.2 or (total and done >= total):
                last[0] = now
                self.progress.emit(done, total)

        weights_manager.download_weights(missing, dest_dir=folder, progress=on_progress,
                                         cancel=self.cancel)
        self.status.emit("Loading model…")
        logger.info("Model weights downloaded")

    def run(self):
        global MODEL_PATH
        try:
            self._download_missing()
        except weights_manager.WeightsDownloadError as e:
            logger.error(f"Model weights download failed ({e.reason}): {e}")
            self.failed.emit("Model Download Failed",
                             f"SharkEye could not download its model weights.\n\n{e}",
                             e.folder or weights_manager.download_dir())
            return
        except Exception as e:
            logger.exception("Model weights download failed")
            self.failed.emit("Model Download Failed",
                             f"SharkEye could not download its model weights.\n\n{e}",
                             weights_manager.download_dir())
            return

        MODEL_PATH = weights_manager.detector_path()
        try:
            # First torch-device decision of the process: on a Mac this may run the
            # Apple GPU startup check (a child process) before MPS is touched here.
            choice = get_device_choice()
            self.device_chosen.emit(choice.label, choice.reason)
            device = torch.device(choice.device)
            logger.info(f"Using device: {device}")
            model = YOLO(MODEL_PATH).to(device)
        except Exception as e:
            logger.exception("Model load failed")
            self.failed.emit("Model Load Failed",
                             f"The detection model could not be loaded:\n{MODEL_PATH}\n\n{e}",
                             os.path.dirname(MODEL_PATH))
            return
        # Warm up the model with one dummy inference so the first real video doesn't
        # pay the one-time kernel-compilation cost mid-run (which showed up as a
        # multi-second blank preview on the very first video).
        try:
            warmup_frame = np.zeros((ORIGINAL_HEIGHT, ORIGINAL_WIDTH, 3), dtype=np.uint8)
            model(warmup_frame, classes=[0], verbose=False)
            logger.info("Model warmup complete")
        except Exception as e:
            logger.warning(f"Model warmup skipped: {e}")

        # Preload + warm up SAM here too. Loading the ~375MB checkpoint (and compiling the
        # first image-encoder kernels) otherwise happened inside the first video's
        # segmentation phase (visible as a ~2s longer first-video "Running Segmentation").
        # A SAM file that cannot be loaded at all would fail every length measurement
        # later, so that is reported like a detector failure.
        try:
            predictor = get_sam_predictor()
        except Exception as e:
            logger.exception("SAM load failed")
            sam = weights_manager.sam_checkpoint_path()
            self.failed.emit("Model Load Failed",
                             f"The segmentation model could not be loaded:\n{sam}\n\n{e}",
                             os.path.dirname(sam))
            return
        try:
            predictor.set_image(np.zeros((640, 640, 3), dtype=np.uint8))
            predictor.reset_image()  # free the warmup embedding; keep the loaded weights
            logger.info("SAM warmup complete")
        except Exception as e:
            logger.warning(f"SAM warmup skipped: {e}")

        self.finished.emit(model)


class MainWindow(QMainWindow):
    resized = pyqtSignal()

    # The screens' widgets and state used to be MainWindow attributes. Code outside the
    # app that drives the window (headless_review_harness.py, the screenshot driver,
    # tests) still reads them there: an attribute the window does not have is looked up
    # on its pages. App code itself names the page (self.home_page.video_list).
    _PAGES = ("home_page", "processing", "review_page")

    def __getattr__(self, name):
        for page_name in type(self)._PAGES:
            page = self.__dict__.get(page_name)
            if page is not None:
                try:
                    return getattr(page, name)
                except AttributeError:
                    pass
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __init__(self):
        super().__init__()
        self.setWindowTitle("SharkEye")
        self.setMinimumWidth(900)

        warn_on_libav_collision()
        self.initialize_settings()
        self.init_ui()
        self._restore_window_geometry()
        self.init_attributes()
        self.setup_signal_handlers()

        # Load + warm up the models on a background thread AFTER the window is shown,
        # so app launch is instant. The user has to select videos before any inference
        # runs, which almost always outlasts the load; `toggle_processing` gates on
        # `self.model_ready` in the rare case they click Process first.
        self.model = None
        self.model_ready = False
        self._model_loading = False
        self._model_loader = None
        self._pending_start = False
        QTimer.singleShot(0, self._start_model_loading)

        # Check for a newer build once the window is up (skipped if the user opted out).
        self.version_check_thread = None
        QTimer.singleShot(0, self.check_for_update)
        QTimer.singleShot(2000, self._offer_pending_upload_retry)

        # Silently refresh help docs from the cloud when a newer version is available.
        self.docs_sync_thread = None
        QTimer.singleShot(0, self.sync_help_docs)

        # First-launch tutorial (skipped after completion, and in --testing / minimal Qt).
        QTimer.singleShot(0, self._maybe_show_tutorial)

    def _maybe_show_tutorial(self):
        maybe_show_tutorial(parent=self, settings_obj=self.settings_obj)

    def initialize_settings(self):
        self.settings_obj = ensure_app_settings()

    def load_drone_settings(self):
        settings_dialog = SettingsDialog(self.settings_obj, self)
        settings_dialog.settings_updated.connect(self.home_page.update_available_drones)
        settings_dialog.detection_labels_page.labels_updated.connect(self.review_page.refresh_label_combos)
        settings_dialog.exec()
        # Pick up a default-speed change made in Playback Settings without needing a restart.
        if hasattr(self.review_page, "speed_cycle_button"):
            self.review_page.frame_player.set_speed(self.review_page.playback_speed)
            self.review_page._check_speed_button(self.review_page.playback_speed)
        # Accessibility color is the same setting the review overlay reads; apply it now
        # so a save in Settings is visible without switching tracks.
        if hasattr(self.review_page, "frame_player"):
            self.review_page.frame_player.set_box_color(self.review_page._review_box_color())

    def check_for_update(self):
        """Kick off a background version check against the Cloud Function on startup."""
        if self.settings_obj.ignore_update:
            return

        build_info = get_build_info()
        if not build_info:
            # Dev run or unstamped build — no commit to compare, so nothing to check.
            return

        os_key = build_info.get("os", "")
        commit = build_info.get("commit", "")
        if not os_key or not commit:
            return

        # Off the GUI thread so a slow/unreachable network never delays app launch.
        self.version_check_task = BackgroundTask(
            lambda: check_version(UPDATE_ENDPOINT, os_key, commit), name="sharkeye-version-check")
        self.version_check_task.start(
            lambda update_available: self.on_version_check_finished(bool(update_available), os_key, ""),
            lambda error: self.on_version_check_finished(False, os_key, error))

    def on_version_check_finished(self, update_available, os_key, error):
        if error:
            # Never interrupt the user over a failed/unreachable update check.
            logger.error(f"Version check failed: {error}")
            return
        if update_available:
            self.show_update_dialog(os_key)

    def show_update_dialog(self, os_key):
        box = QMessageBox(self)
        box.setWindowTitle("Update Available")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText("A new version of SharkEye is available.")
        box.setInformativeText(
            "Download the latest version?"
        )

        download_btn = box.addButton("Update", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Close", QMessageBox.ButtonRole.RejectRole)

        dont_ask_checkbox = QCheckBox("Don't check for updates again")
        box.setCheckBox(dont_ask_checkbox)

        box.exec()

        if dont_ask_checkbox.isChecked():
            self.settings_obj.ignore_update = True

        if box.clickedButton() is download_btn:
            download_url = f"{UPDATE_ENDPOINT}?user_os={os_key}"
            QDesktopServices.openUrl(QUrl(download_url))

    def _processing_services(self):
        """The worker classes a run starts (they live in this module)."""
        return ProcessingServices(worker_cls=VideoProcessingWorker, job_cls=PostProcessJob,
                                  signals_cls=PostProcessSignals,
                                  annotation_settings=get_annotation_settings)

    def init_attributes(self):
        # The run state (queue, worker threads, post-process pool, progress dialog) is
        # the processing controller's (sharkeye.ui.pages.processing).
        self.processing = ProcessingController(self, self._processing_services())
        self.home_page.process_requested.connect(self.processing.toggle_processing)
        self.api_url = UPLOAD_API_URL
        self.progress_dialog = None
        self.confidence_threshold = .4 
        self.cleanup_trees = False
        self.current_flight_location = None
        self.review_page._init_review_state()

    def init_ui(self):
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)
        self.layout.setContentsMargins(0, 0, 0, 0)

        self.setup_home_banner()
        self.setup_content_widget()
        self.setup_stack_widget()
        self.home_page.setup_home_page()
        self.review_page.setup_review_widget()
        setup_tutorial_tooltips(self)

    def sync_help_docs(self):
        """Kick off a background help-docs sync against the Cloud Function on startup."""
        self.docs_sync_task = BackgroundTask(lambda: _sync_help_docs(UPDATE_ENDPOINT),
                                             name="sharkeye-docs-sync")
        self.docs_sync_task.start(
            lambda updated: self.on_docs_sync_finished(bool(updated), ""),
            lambda error: self.on_docs_sync_finished(False, error))

    def on_docs_sync_finished(self, updated, error):
        if error:
            logger.error(f"Help docs sync failed: {error}")
            return
        if updated:
            logger.info("Help docs updated from cloud")

    def show_help_docs(self):
        guide_path = resolve_help_guide_path()
        if not os.path.exists(guide_path):
            QMessageBox.warning(
                self,
                "Help Unavailable",
                f"Help guide not found:\n{guide_path}",
            )
            return

        help_window = getattr(self, "_help_docs_window", None)
        if help_window is None or not help_window.isVisible():
            self._help_docs_window = HelpDocsWindow(guide_path, parent=self)
            self._help_docs_window.replay_tutorial_requested.connect(self.replay_tutorial)
            self._help_docs_window.show()
            return

        self._help_docs_window.raise_()
        self._help_docs_window.activateWindow()

    def replay_tutorial(self):
        """Restart the interactive guided tour from the Help window."""
        if getattr(self, "_guided_tour", None) is not None:
            QMessageBox.information(
                self,
                "Tutorial In Progress",
                "The tutorial is already running.",
            )
            return
        help_window = getattr(self, "_help_docs_window", None)
        if help_window is not None:
            help_window.close()
        if hasattr(self, "stack_widget") and hasattr(self, "home_widget"):
            self.stack_widget.setCurrentWidget(self.home_widget)
            if hasattr(self, "toggle_banner_buttons"):
                self.toggle_banner_buttons(review=False)
        start_guided_tour(self)

    def show_report_problem(self):
        dialog = ReportProblemDialog(parent=self)
        dialog.exec()

    def _start_model_loading(self):
        """Kick off weight download (if needed) + model load + warmup on a background
        QThread (see ModelLoader). No-op while a load is already running."""
        if self._model_loading or self.model_ready:
            return
        # A Retry clicked in the failure dialog arrives before the previous loader
        # thread has processed its queued quit(). Let it end before the reference to it
        # is replaced; a QThread collected while running aborts the process.
        old = getattr(self, "_model_thread", None)
        if old is not None:
            # Bounded; a thread still running is kept referenced until it finishes.
            # Its finished signal already calls deleteLater.
            retire_thread(old, getattr(self, "_model_loader", None), delete=False)
        self._model_loading = True
        self._model_thread = QThread()
        self._model_loader = ModelLoader()
        self._model_loader.moveToThread(self._model_thread)
        self._model_thread.started.connect(self._model_loader.run)
        queued = Qt.ConnectionType.QueuedConnection  # emitted on the loader thread
        self._model_loader.status.connect(self._on_model_status, queued)
        self._model_loader.device_chosen.connect(self._on_device_chosen, queued)
        self._model_loader.progress.connect(self._on_model_download_progress, queued)
        self._model_loader.finished.connect(self._on_models_ready, queued)
        self._model_loader.failed.connect(self._on_model_load_failed, queued)
        for sig in (self._model_loader.finished, self._model_loader.failed):
            sig.connect(self._model_thread.quit)
            sig.connect(self._model_loader.deleteLater)
        self._model_thread.finished.connect(self._model_thread.deleteLater)
        self._model_thread.start()

    def _on_device_chosen(self, label, reason):
        """Show which device the models run on, and why, in the status bar."""
        if not hasattr(self, "_device_label"):
            self._device_label = QLabel()
            self.statusBar().addPermanentWidget(self._device_label)
        self._device_label.setText(f"Device: {label}")
        self._device_label.setToolTip(f"{label}: {reason}\n"
                                      "Change it in Settings → Processing Device.")
        if label == "CPU" and "failed" in reason:
            # A fallback the user should notice (CPU is several times slower).
            self._device_label.setText(f"Device: CPU (Apple GPU failed a startup check)")

    def _set_model_status(self, text):
        """Show load/download state in the status bar, and on the Process button when
        the user is waiting on it."""
        if text:
            self.statusBar().showMessage(text)
        else:
            self.statusBar().clearMessage()
        if self._pending_start and text:
            self.home_page.process_button.setText(text)

    def _on_model_status(self, text):
        self._set_model_status(text)

    def _on_model_download_progress(self, done, total):
        mb = lambda n: f"{n / 1e6:,.0f}"
        if total:
            text = f"Downloading model weights… {mb(done)} MB of {mb(total)} MB"
        else:
            text = f"Downloading model weights… {mb(done)} MB"
        self._set_model_status(text)

    def _restore_process_button(self):
        self.home_page.process_button.setEnabled(True)
        self.home_page.process_button.setText("Process Videos")

    def _on_models_ready(self, model):
        """Runs on the main thread once background loading finishes."""
        self._model_loading = False
        self._model_loader = None
        self.model = model
        self.model_ready = True
        self._set_model_status("")
        logger.info("Models ready")
        # If the user already clicked Process while the model was loading, start now.
        if self._pending_start:
            self._pending_start = False
            self._restore_process_button()
            self.processing.start_processing()

    def _on_model_load_failed(self, title, message, folder):
        """Download or load failed: never leave the UI waiting. Offer Retry (which
        resumes a pending Process click) and show where the weights belong."""
        self._model_loading = False
        self._model_loader = None
        self.model_ready = False
        self._set_model_status("Model weights not loaded")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle(title)
        box.setText(message)
        box.setInformativeText(
            f"Model folder:\n{folder}\n\nCheck the internet connection and free disk "
            "space, then click Retry. You can also copy the model files into that folder.")
        retry = box.addButton("Retry", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.setDefaultButton(retry)
        box.exec()
        if box.clickedButton() is retry:
            # Keep _pending_start: processing starts by itself once the retry succeeds.
            self._start_model_loading()
            return
        self._pending_start = False
        self._restore_process_button()

    def setup_signal_handlers(self):
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    def setup_home_banner(self):
        # Banner container with left/right buttons and centered logo
        banner_widget = QWidget()
        banner_widget.setStyleSheet(banner_surface_style())
        # A grid whose single cell holds three overlapping full-width layers (left group,
        # right group, logo). The logo therefore centers on the *whole* banner width, so it
        # never drifts when the leading/trailing button groups differ in width.
        banner_layout = QGridLayout(banner_widget)
        banner_layout.setContentsMargins(20, 8, 20, 8)

        # Left button (exposed as attribute for later connections)
        self.banner_left_button = self._make_banner_button(
            "Review Previous Experiments", "clock-history.svg", "Previous Experiments")
        self.banner_left_button.clicked.connect(lambda: setattr(self.review_page, "reviewing_history", True))
        self.banner_left_button.clicked.connect(self.go_to_review_history) # sets top widget as review

        logo_label = QLabel()
        logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_label.setScaledContents(False)
        logo_label.setFixedHeight(40)
    
        self._logo_label = logo_label
        self._logo_source = QPixmap(resource_path('assets/images/logo-white.png'))
        self._logo_dpr = None
        self._refresh_logo()

        # Right button (exposed as attribute for later connections)
        self.banner_right_button = self._make_banner_button(
            "Settings", "gear-fill.svg", "Settings")
        self.banner_right_button.clicked.connect(self.load_drone_settings)

        # Help used to live in a bottom QMenuBar as a bare top-level QAction, which macOS
        # simply does not render — so it was invisible in the Mac build. It's a banner
        # button now, available from both the home and review screens.
        self.banner_help_button = self._make_banner_button(
            "Help", "question-circle-fill.svg", "Open the user guide")
        self.banner_help_button.clicked.connect(self.show_help_docs)

        self.banner_report_button = self._make_banner_button(
            "Report a Problem", "exclamation-circle-fill.svg",
            "Send feedback to the SharkEye team")
        self.banner_report_button.clicked.connect(self.show_report_problem)

        # Trailing group: settings + help + report, sized to their content so it hugs
        # the right edge without spanning the cell (a full-width sibling would repaint
        # over — and erase — the left button beneath it).
        right_group = QWidget()
        right_row = QHBoxLayout(right_group)
        right_row.setContentsMargins(0, 0, 0, 0)
        right_row.setSpacing(8)
        right_row.addWidget(self.banner_right_button)
        right_row.addWidget(self.banner_help_button)
        right_row.addWidget(self.banner_report_button)

        # All three occupy cell (0, 0). Each is content-sized and edge/center-aligned, so
        # they sit at the left edge, right edge, and true center without overlapping — the
        # logo is centered on the full banner width regardless of the side groups' widths.
        v_center = Qt.AlignmentFlag.AlignVCenter
        banner_layout.addWidget(self.banner_left_button, 0, 0, Qt.AlignmentFlag.AlignLeft | v_center)
        banner_layout.addWidget(right_group, 0, 0, Qt.AlignmentFlag.AlignRight | v_center)
        banner_layout.addWidget(logo_label, 0, 0, Qt.AlignmentFlag.AlignCenter)

        banner_widget.setFixedHeight(60)
        self.layout.addWidget(banner_widget)

        # keep reference for tests/other code
        self.banner = banner_widget

    def _make_banner_button(self, text, icon_name, tooltip):
        """Build a labelled banner button (icon + text) on the fixed navy brand surface.

        Icon-only chrome was unlabelled and unguessable; every banner control now carries
        its name. Width follows the label instead of the old fixed 40x40.
        """
        button = QPushButton(f" {text}")
        button.setIcon(banner_icon(resource_path(f"assets/images/{icon_name}")))
        button.setMinimumHeight(32)
        button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        button.setFlat(True)
        button.setStyleSheet(BANNER_BUTTON)
        button.setToolTip(tooltip)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        return button

    def toggle_banner_buttons(self, review=True):
        self.banner_left_button.clicked.disconnect()
        # self.banner_right_button.clicked.disconnect()
        self.banner_left_button.setEnabled(True)
        self.banner_right_button.setEnabled(True)
        self.banner_left_button.show()
        self.banner_right_button.show()

        # Help and Report a Problem are reachable from every screen — they are
        # deliberately never disabled here.
        self.banner_help_button.setEnabled(True)
        self.banner_help_button.show()
        self.banner_report_button.setEnabled(True)
        self.banner_report_button.show()

        if review == True:
            # Review Window
            self.banner_left_button.setText(" Home")
            self.banner_left_button.setIcon(banner_icon(resource_path("assets/images/house-fill.svg")))
            self.banner_left_button.setToolTip("Go to Home")
            self.banner_left_button.clicked.connect(self.go_to_home)

            # Allow home when there is nothing to confirm (no detections)
            show_home = (not self.review_page.confirming_detections) or (not self.review_page.sorted_tracks)
            self.banner_left_button.setVisible(show_home)
            self.banner_left_button.setEnabled(show_home)

            # Settings is unavailable mid-review; hide it rather than leaving a greyed
            # label sitting next to Help.
            self.banner_right_button.setEnabled(False)
            self.banner_right_button.hide()
        else:
            # Home Screen
            self.banner_left_button.setText(" Review Previous Experiments")
            self.banner_left_button.setIcon(banner_icon(resource_path("assets/images/clock-history.svg")))
            self.banner_left_button.setFlat(True)
            self.banner_left_button.setStyleSheet(BANNER_BUTTON)
            self.banner_left_button.setToolTip("Previous Experiments")

            self.banner_left_button.clicked.connect(lambda: setattr(self.review_page, "reviewing_history", True))
            self.banner_left_button.clicked.connect(self.go_to_review_history) # sets top widget as review

            self.banner_right_button.setText(" Settings")
            self.banner_right_button.setIcon(banner_icon(resource_path("assets/images/gear-fill.svg")))
            self.banner_right_button.setEnabled(True)
            self.banner_right_button.setToolTip("Settings")

    def setup_content_widget(self):
        # Create a container for the rest of the content
        self.content_widget = QWidget()
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(20, 0, 20, 20)

    def setup_stack_widget(self):
        self.stack_widget = QStackedWidget()
        self.content_layout.addWidget(self.stack_widget)

        # Add the content widget to the main layout
        self.layout.addWidget(self.content_widget, 1)

        self.home_page = HomePage(self)
        self.home_widget = self.home_page
        self.review_page = ReviewPage(self)
        self.review_widget = self.review_page

        self.stack_widget.addWidget(self.home_widget)
        self.stack_widget.addWidget(self.review_widget)

    def go_to_review_history(self):
        self.review_page.confirming_detections = False
        self.review_page.reviewing_history = True
        self.stack_widget.setCurrentWidget(self.review_widget)
        self.review_page.setup_review_dropdown(select_newest=True)
        self.review_page.edit_mode = False
        self.review_page.render_historical_experiments()
        self.toggle_banner_buttons(review=True)
        self.review_page._enable_review_frame_controls()

    def go_to_home(self):
        if len(self.review_page.historical_label_changes) > 0:
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle("Unsaved Label Changes")
            msg_box.setText("You have unsaved label changes. Save changes before returning home?")
            
            save_button = msg_box.addButton("Save and Return", QMessageBox.ButtonRole.YesRole)
            discard_button = msg_box.addButton("Return Without Saving", QMessageBox.ButtonRole.NoRole)
            cancel_button = msg_box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            msg_box.layout().setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)

            msg_box.exec()
            clicked_button = msg_box.clickedButton()

            if clicked_button == save_button:
                self.review_page._save_historical_label_changes()
            elif clicked_button == discard_button:
                self.review_page.historical_label_changes = {}
            else:
                return  # cancel pressed            

        # Clean up generated files and folders
        if self.cleanup_trees:
            self.processing.remove_output_dir()
        
        # Reset processing state: timer, queue, the finished run's tracks
        self.processing.reset_run()
        self.home_page.process_button.setText("Process Videos")

        # Clear frame player
        self.review_page.frame_player.clear_frame()

        # Clear video list and reset buttons
        self.home_page.clear_queue()

        # Reset tracking data
        self.review_page.sorted_tracks = []
        self.review_page.current_detection_index = 0
        
        # Reset button states
        self.home_page.set_inputs_enabled(True)
        self.home_page.update_remove_buttons()  # list is now empty: hides Remove All, disables Process

        self.review_page.confirming_detections = False
        self.review_page.reviewing_history = False
        self.review_page.edit_mode = False
        
        # Switch to home widget
        self.stack_widget.setCurrentWidget(self.home_widget)
        self.toggle_banner_buttons(review=False)

    def closeEvent(self, event):
        if self.processing.is_processing:
            event.ignore()
            self.processing.confirm_cancel_processing()
            return

        if _ACTIVE_UPLOAD_JOBS:
            reply = QMessageBox.question(
                self, "Upload in Progress",
                "A cloud upload is still running. Quit anyway?\n\n"
                "It will be offered for retry the next time SharkEye starts.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        if self._model_loading and self._model_loader is not None:
            # Stop a weight download (its .part file is removed) and let the loader
            # thread end before Qt tears it down.
            self._model_loader.cancel.set()
            retire_thread(self._model_thread, self._model_loader, timeout_ms=3000, delete=False)
        release_sam_model()
        # Clean up generated files and folders
        if self.cleanup_trees:
            self.processing.remove_output_dir()
            
        self._save_window_state()
        # Ensure threads are properly closed (bounded wait; nothing is processing here)
        self.processing.shutdown()
        event.accept()

    def _offer_pending_upload_retry(self):
        """Offer to retry uploads that failed or were cut off (e.g. the app closed)."""
        if _ACTIVE_UPLOAD_JOBS:
            return
        pending = pending_upload_experiments()
        if not pending:
            return
        box = QMessageBox(self)
        box.setWindowTitle("Unfinished Uploads")
        box.setText(f"{len(pending)} experiment upload(s) did not finish last time:\n"
                    + "\n".join(Path(p).name for p in pending[:10])
                    + ("\n…" if len(pending) > 10 else "")
                    + "\n\nRetry now?")
        retry_btn = box.addButton("Retry now", QMessageBox.ButtonRole.AcceptRole)
        forget_btn = box.addButton("Don't upload", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is retry_btn:
            start_background_upload(self, pending, api_url=self.api_url)
        elif clicked is forget_btn:
            for p in pending:
                write_upload_state(p, status="abandoned")
        
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resized.emit()

    # --- Window size/position (audit A1) and HiDPI logo (A4) ------------------

    def _restore_window_geometry(self):
        """Reopen where the user left the window; on first launch size it from the
        screen it opens on (was a fixed 1000x800 at 100,100, taller than a 768 px
        laptop's usable height)."""
        saved = self.settings_obj.window_geometry
        if isinstance(saved, QByteArray) and not saved.isEmpty() and self.restoreGeometry(saved):
            return
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            self.resize(1000, 800)
            return
        avail = screen.availableGeometry()
        width = min(max(int(avail.width() * 0.8), self.minimumWidth()), 1400, avail.width())
        height = min(int(avail.height() * 0.85), 1000)
        self.resize(width, height)
        self.move(avail.center() - self.rect().center())

    def _save_window_state(self):
        try:
            self.settings_obj.window_geometry = self.saveGeometry()
            if getattr(self.review_page, "_review_split_ready", False):
                self.settings_obj.review_splitter_state = self.review_page.review_splitter.saveState()
        except Exception as e:  # never block quitting over a preference
            logger.warning(f"Could not save window state: {e}")

    def _refresh_logo(self):
        """Render the banner logo at the window's device pixel ratio; re-run when the
        window moves to a screen with another ratio."""
        label = getattr(self, "_logo_label", None)
        if label is None or self._logo_source.isNull():
            return
        dpr = label.devicePixelRatioF()
        if dpr == self._logo_dpr:
            return
        self._logo_dpr = dpr
        pixmap = self._logo_source.scaledToHeight(int(40 * dpr), Qt.TransformationMode.SmoothTransformation)
        pixmap.setDevicePixelRatio(dpr)
        label.setPixmap(pixmap)

    def showEvent(self, event):
        super().showEvent(event)
        handle = self.windowHandle()
        if handle is not None and not getattr(self, "_screen_hooked", False):
            self._screen_hooked = True
            handle.screenChanged.connect(lambda _screen: self._refresh_logo())
        self._refresh_logo()


def signal_handler(signum, frame):
    logger.info(f"Received signal {signum}")
    QApplication.quit()

class HeadlessVideoProcessor(_batch.HeadlessVideoProcessor):
    """The headless batch's per-video processor (sharkeye.pipeline.batch), with this
    module's old positional order (video_path, model, output_dir, drone_type, altitude)."""

    def __init__(self, video_path, model, output_dir, drone_type="Air 2S", altitude=40.0, **kwargs):
        super().__init__(video_path, model, output_dir, drone_type=drone_type,
                         altitude=altitude, **kwargs)


def mass_prediction(video_paths, current_output_dir, drone_type="Air 2S", altitude=40.0,
                    flight_location=""):
    """The headless batch (sharkeye.pipeline.batch.mass_prediction); downloads missing
    weights first and points this module's MODEL_PATH at the detector it used."""
    global MODEL_PATH
    rows = _batch.mass_prediction(video_paths, current_output_dir, drone_type=drone_type,
                                  altitude=altitude, flight_location=flight_location)
    MODEL_PATH = weights_manager.detector_path()
    return rows

def parse_args(): 
    parser = argparse.ArgumentParser(description="Run headless object tracking on videos.")
    parser.add_argument('--testing', action='store_true', help='Enables testing for app in headless environment')
    parser.add_argument('--input_dir', type=str, required=False, help='Directory containing videos to process (.mp4/.mov, case-insensitive)')
    parser.add_argument('--output_dir', type=str, default='./headless_predictions', help='Directory to store output predictions and CSV')
    parser.add_argument('--drone', type=str, default='Air 2S', help='Drone model, for per-video FOV / length calibration')
    parser.add_argument('--altitude', type=float, default=40.0, help='Flight altitude in meters, for length calibration')
    parser.add_argument('--location', type=str, default='', help='Flight location written to the CSV')
    parser.add_argument('--smoke-test', nargs='?', const='', default=None, metavar='REPORT',
                        help='CI check for the built app: load every model once without a window, '
                             'exit 0 on success and 1 on failure; progress goes to REPORT if given')
    return parser.parse_args()


def run_smoke_test(report_path=''):
    """`--smoke-test [REPORT]`: prove a (frozen) build can do real work, then exit.

    CI runs this on the PyInstaller output, which otherwise is never launched; it catches
    packaging mistakes such as a missing torchvision native ops library. It imports the
    full stack, builds MainWindow on the `minimal` Qt platform, runs YOLO and SAM once,
    and exits 0, or 1 with a traceback. The Qt event loop never starts, so the update
    check, help-docs sync, tutorial and background model loader (all queued with
    QTimer.singleShot) never run. Windowed builds have no console, so progress is also
    written to REPORT.
    """
    import traceback
    report = open(report_path, 'w', encoding='utf-8') if report_path else None

    def log(msg):
        line = f"[smoke] {msg}"
        if report:
            report.write(line + "\n")
            report.flush()
        if sys.stderr:
            print(line, file=sys.stderr, flush=True)

    code = 1
    try:
        os.environ["QT_QPA_PLATFORM"] = "minimal"
        import torch
        import torchvision
        from torchvision.ops import nms
        log(f"torch {torch.__version__} (cuda {torch.version.cuda}), torchvision {torchvision.__version__}, "
            f"frozen={getattr(sys, 'frozen', False)}")
        nms(torch.tensor([[0., 0., 10., 10.], [1., 1., 11., 11.]]), torch.tensor([0.9, 0.8]), 0.5)
        log("torchvision::nms OK")
        app = QApplication(sys.argv[:1])
        apply_theme(app)
        window = MainWindow()
        log("MainWindow built")
        if sys.platform == "darwin":
            # Exercise the Apple GPU startup check's re-launch path (in a frozen app:
            # the executable with --probe-mps). Informational: CI runners cannot use
            # MPS, so a failed check is expected there.
            import device_select
            ok, detail = device_select.run_mps_probe(timeout=90)
            log(f"Apple GPU startup check: {'passed' if ok else 'failed'} ({detail})")
        choice = get_device_choice()
        log(f"device: {choice.label} ({choice.reason})")
        device = torch.device(choice.device)
        model = YOLO(MODEL_PATH).to(device)
        model(np.zeros((ORIGINAL_HEIGHT, ORIGINAL_WIDTH, 3), dtype=np.uint8), classes=[0], verbose=False)
        log(f"YOLO inference OK on {device}")
        predictor = get_sam_predictor()
        predictor.set_image(np.zeros((640, 640, 3), dtype=np.uint8))
        log("SAM OK")
        find_pixel_length(np.pad(np.ones((20, 60), dtype=bool), 5))
        log("mask measurement OK")
        code = 0
        log("PASS")
    except BaseException:
        log("FAIL\n" + traceback.format_exc())
    finally:
        if report:
            report.close()
    # Hard exit: skip Qt/torch teardown, which is not what this checks.
    os._exit(code)

def _install_qt_message_filter():
    """Route Qt's own log messages through Python, dropping one known-benign
    warning that clutters startup logs on macOS.

    During UI construction Qt emits 'QImage::QImage(), XPM is not supported'
    (from a bundled icon / the third-party SwitchControl widget). It has no
    functional effect -- the widgets still render -- so we suppress just that
    line and forward every other Qt message to stderr unchanged.
    """
    def handler(msg_type, context, message):
        if "XPM is not supported" in message:
            return
        print(message, file=sys.stderr)
    qInstallMessageHandler(handler)


if __name__ == '__main__':
    install_crash_handlers()
    _install_qt_message_filter()
    args = parse_args()
    if args.smoke_test is not None:
        run_smoke_test(args.smoke_test)
    if args.input_dir and args.output_dir:
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        # Case-insensitive, de-duped, sorted list (not a generator) so real ".MP4" drone
        # files match and the `if not video_paths` guard actually works.
        video_paths = find_videos(input_dir)
        if not video_paths:
            logger.warning(f"No videos found under {input_dir}")
            exit(1)

        # Run prediction
        output_dir.mkdir(parents=True, exist_ok=True)
        results = mass_prediction(video_paths=video_paths, current_output_dir=output_dir,
                                  drone_type=args.drone, altitude=args.altitude,
                                  flight_location=args.location)

        # Save results to CSV (the detection-CSV columns, every video's rows)
        if results:
            csv_path = output_dir / "output.csv"
            write_output_csv(results, csv_path)
            logger.info(f"Results saved to {csv_path}")
        else:
            logger.warning("No valid tracks were found.")
    else:
        if args.testing:
            os.environ["QT_DEBUG_PLUGINS"] = "1"
            os.environ["QT_QPA_PLATFORM"] = "minimal"
        # freeze_support() already handled at import time (top of file).
        app = QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(True)
        apply_theme(app)

        app_icon_path = {
            'win32': 'assets/logo/SharkEye.ico',
            'darwin': 'assets/logo/SharkEye.icns'
        }.get(sys.platform, 'assets/logo/SharkEye.iconset/icon_32x32.png')

        app.setWindowIcon(QIcon(resource_path(app_icon_path)))

        window = MainWindow()
        window.show()
        sys.exit(app.exec())