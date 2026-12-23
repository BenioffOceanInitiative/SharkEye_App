"""Headless batch prediction over a list of videos, on the GUI's pipeline.

Used by ``sharkeye_app.py --input_dir/--output_dir``, ``headless_prediction.py`` and
``build_logging.py``. Each video runs ``inference.run_video`` (the GUI's detection loop),
then SAM on the significant tracks and the GUI's detection-CSV writer, all on this
thread. The thresholds and the drone/FOV map come from the app settings
(``AppSettings``), as in the GUI; without PyQt6 the settings defaults are used.

Output per batch (``output_dir``): ``detection_results/<video>.csv`` (byte-for-byte the
GUI's per-video CSV), ``frames/`` and ``masks/`` (the GUI's), ``processing_logs.json``,
and the callers write ``output.csv``: every video's rows with the same columns. The
GUI's ``tracking_gifs/`` clips and ``shark_frames/`` training export are not made.

Importing this module does not import PyQt (torch is imported by the callers that
load YOLO, and by SAM on first use).
"""
import csv
import json
import time
from pathlib import Path

import cv2

import weights_manager
from log_config import get_logger
from tracking import CustomTracker, load_drone_settings
from sharkeye.build_info import get_build_info
from sharkeye.pipeline.inference import run_video
from sharkeye.pipeline.postprocess import segment_tracks
from sharkeye.storage.experiment import (DETECTION_CSV_FIELDS, detection_results_dir,
                                         write_detections_csv)

logger = get_logger("sharkeye.app")

VIDEO_EXTENSIONS = {".mp4", ".mov"}


def detection_settings():
    """(confidence_threshold, min_frames) from the app settings, as the GUI reads them;
    the settings defaults when the settings store cannot be opened (no PyQt6)."""
    from sharkeye.settings import AppSettings, Key, default
    try:
        s = AppSettings()
        return s.confidence_threshold, s.min_frames
    except Exception as e:  # noqa: BLE001 - e.g. a CLI without PyQt6
        logger.info(f"App settings unavailable ({e}); using the default thresholds")
        return float(default(Key.CONFIDENCE_THRESHOLD)), int(default(Key.MIN_FRAMES))


def find_videos(input_dir):
    """Every .mp4/.mov under ``input_dir`` (recursive, case-insensitive, sorted, de-duped)."""
    input_dir = Path(input_dir)
    return sorted({p for p in input_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS})


def get_video_length(video_path):
    """Duration in seconds from the container's frame count and fps."""
    video = cv2.VideoCapture(str(video_path))
    fps = video.get(cv2.CAP_PROP_FPS)
    frame_count = float(video.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps
    video.release()
    return duration


def ensure_weights(progress_bar=True):
    """Download any missing model weights (detector + SAM), with a tqdm bar."""
    missing = weights_manager.missing_weights()
    if not missing:
        return
    logger.info(f"Model weights missing ({', '.join(missing)}); downloading to "
                f"{weights_manager.download_dir()}")
    bar = None
    if progress_bar:
        from tqdm import tqdm
        bar = tqdm(total=0, unit="B", unit_scale=True, desc="Downloading model weights")

    def _progress(done, total, _name):
        if bar is not None:
            bar.total = total or None
            bar.n = done
            bar.refresh()

    weights_manager.download_weights(missing, progress=_progress)
    if bar is not None:
        bar.close()


def write_output_csv(rows, csv_path):
    """The batch's combined output.csv: the detection-CSV columns, every video's rows."""
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DETECTION_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class HeadlessVideoProcessor:
    """One video through the GUI pipeline without Qt; ``run()`` returns its CSV rows.

    ``sam_model_path`` None uses the app's SAM checkpoint (``weights_manager``), as the
    GUI does. ``confidence_threshold``/``min_frames``/``drone_settings`` default to the
    app settings. ``progress_update`` holds the last percent, for old callers."""

    def __init__(self, video_path, model, output_dir, sam_model_path=None,
                 drone_type="Air 2S", altitude=40.0, drone_settings=None, *,
                 flight_location="", confidence_threshold=None, min_frames=None,
                 model_path=None, build_info=None):
        self.video_path = video_path
        self.model = model
        self.output_dir = output_dir
        self.sam_model_path = str(sam_model_path) if sam_model_path else None
        self.drone_type = drone_type
        self.altitude = float(altitude)
        self.drone_settings = drone_settings if drone_settings is not None else load_drone_settings()
        self.flight_location = flight_location
        if confidence_threshold is None or min_frames is None:
            conf, frames = detection_settings()
            confidence_threshold = conf if confidence_threshold is None else confidence_threshold
            min_frames = frames if min_frames is None else min_frames
        self.confidence_threshold = float(confidence_threshold)
        self.min_frames = int(min_frames)
        self.model_path = model_path if model_path is not None else weights_manager.detector_path()
        self.build_info = build_info if build_info is not None else get_build_info()
        self.progress_update = 0
        self.segmentation_duration = 0.0

    def _set_progress(self, value):
        self.progress_update = value

    def run(self):
        video_path = str(self.video_path)
        tracker = CustomTracker(min_frames=self.min_frames,
                                confidence_threshold=self.confidence_threshold,
                                sam_model_path=self.sam_model_path)
        # Unknown drone/resolution: warn and keep the default FOV (the GUI refuses to
        # start such a video instead; a batch keeps going).
        result = run_video(video_path, self.model, output_dir=str(self.output_dir),
                           drone_type=self.drone_type, altitude=self.altitude,
                           drone_settings=self.drone_settings,
                           detection_threshold=self.confidence_threshold, tracker=tracker,
                           strict_fov=False, on_progress=self._set_progress)
        # Drop the per-frame buffers (the GUI's clip/training export input; not made here).
        for track in result.tracks.values():
            track.pop('frames', None)
        segment_tracks(result.tracker, result.tracks, result.best_frames,
                       str(self.output_dir), video_path)
        self.segmentation_duration = sum(t.get('segmentation_duration', 0.0) or 0.0
                                         for t in result.tracks.values())
        return write_detections_csv(
            result.tracks, detection_results_dir(str(self.output_dir)), result.tracker,
            video_path=video_path, flight_location=self.flight_location,
            drone_type=self.drone_type, altitude=self.altitude,
            model_path=self.model_path, build_info=self.build_info)


def load_detector(model_path=None):
    """YOLO on the app's device choice (SHARKEYE_DEVICE, CUDA, Apple GPU check, CPU)."""
    from ultralytics import YOLO
    from utility import select_torch_device
    model_path = model_path or weights_manager.detector_path()
    device = select_torch_device()
    logger.info(f"Using device: {device}")
    return YOLO(model_path).to(device)


def mass_prediction(video_paths, current_output_dir, sam_model_path=None, drone_type="Air 2S",
                    altitude=40.0, flight_location="", model=None):
    """Run every video through the pipeline; returns all CSV rows and writes
    ``processing_logs.json`` (per video: length, tracks, wall time, SAM time)."""
    from tqdm import tqdm
    ensure_weights()
    model_path = weights_manager.detector_path()
    if model is None:
        model = load_detector(model_path)
    drone_settings = load_drone_settings()
    confidence_threshold, min_frames = detection_settings()
    build_info = get_build_info()
    current_output_dir = Path(current_output_dir)
    current_output_dir.mkdir(parents=True, exist_ok=True)

    videos_tqdm = tqdm(video_paths)
    all_track_results = []
    processing_logs = {}
    for path in videos_tqdm:
        videos_tqdm.set_description(f"Processing {path}")
        path_start = time.perf_counter()
        processor = HeadlessVideoProcessor(
            path, model, current_output_dir, sam_model_path=sam_model_path,
            drone_type=drone_type, altitude=altitude, drone_settings=drone_settings,
            flight_location=flight_location, confidence_threshold=confidence_threshold,
            min_frames=min_frames, model_path=model_path, build_info=build_info)
        path_results = processor.run()
        processing_logs[Path(path).name] = {
            'video_length': get_video_length(path),
            'total_tracks': len(path_results),
            'total_processing_duration': time.perf_counter() - path_start,
            'total_segmentation_duration': processor.segmentation_duration,
        }
        all_track_results.extend(path_results)

    with open(current_output_dir / "processing_logs.json", "w") as f:
        json.dump(processing_logs, f)
    return all_track_results
