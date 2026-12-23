"""An experiment folder on disk: validation, display names, notes, partial-output
cleanup and the per-video detection CSV (moved verbatim from sharkeye_app.py).

No Qt. ``write_detections_csv`` takes the detector path and build info as arguments
because the GUI's ``MODEL_PATH`` can change at run time; ``sharkeye_app`` keeps a
wrapper with the old signature.
"""
import csv
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

import review_status as rs
from log_config import get_logger
from tracking import CustomTracker

# Same logger name as before the move, so log lines read exactly as they did.
logger = get_logger("sharkeye.app")


def validate_experiment_folder(experiment_folder):
    """
    Returns True if experiment folder contains nonempty detection results folder, else False.
    """
    detection_results_path  = Path(experiment_folder) / "detection_results"
    if not detection_results_path.exists() or len(os.listdir(detection_results_path)) == 0:
        return False
    return True


def validate_experiment_date(date_str):
    """
    Returns True if date_str matches the format <mmddYYYY_HHMMSS>, else False.
    """
    try:
        datetime.strptime(date_str, "%m%d%Y_%H%M%S")
        return True
    except Exception:
        return False


def get_experiment_video_names(experiment_path: Path) -> list[str]:
    """Return sorted unique video basenames for an experiment folder."""
    video_names = set()
    gif_dir = experiment_path / "tracking_gifs"
    if gif_dir.is_dir():
        for f in gif_dir.iterdir():
            if f.name.lower().endswith((".mp4", ".gif")):
                # Example: "clip.mp4_1.gif" or "TRIMMED_2023-05-05_Transect_DJI_0516.mp4_1.gif"
                parts = f.name.rsplit("_", 1)
                if len(parts) == 2:
                    video_names.add(parts[0])
                else:
                    video_names.add(f.stem)

    if not video_names:
        results_dir = experiment_path / "detection_results"
        if results_dir.is_dir():
            for f in results_dir.iterdir():
                if f.suffix.lower() == ".csv":
                    video_names.add(f.name.removesuffix(".csv"))

    return sorted(video_names)


def add_experiment_info(experiment_path: Path): 
    """
    Given an experiment folder name (e.g. "09252025_110653"), returns a string like "(1 video, 3 sharks)".
    Counts videos by unique video basenames in the masks folder, and sharks by number of mask images.
    """
    gif_dir = os.path.join(experiment_path, "tracking_gifs")
    if not os.path.isdir(gif_dir):
        return "(0 video, 0 sharks)"

    gif_files = [f for f in os.listdir(gif_dir) if f.lower().endswith((".mp4", ".gif"))]
    video_names = get_experiment_video_names(experiment_path)
    num_videos = len(video_names)
    num_sharks = len(gif_files)
    return f"({num_videos} video{'s' if num_videos != 1 else ''}, {num_sharks} detection{'s' if num_sharks != 1 else ''})"


EXPERIMENT_NOTE_FILENAME = "experiment_note.txt"


def get_experiment_note_path(exp_dir: Path) -> Path:
    return exp_dir / EXPERIMENT_NOTE_FILENAME


def default_experiment_note(video_names: list[str]) -> str:
    return ", ".join(video_names)


def read_experiment_note(exp_dir: Path) -> str:
    path = get_experiment_note_path(exp_dir)
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    video_names = get_experiment_video_names(exp_dir)
    if video_names:
        return default_experiment_note(video_names)
    return ""


def write_experiment_note(exp_dir: Path, note: str) -> None:
    path = get_experiment_note_path(exp_dir)
    note = note.strip()
    if note:
        path.write_text(note, encoding="utf-8")
    elif path.exists():
        path.write_text("", encoding="utf-8")


def build_experiment_display_name(experiment_folder: str, exp_dir: Path) -> str:
    exp_date = format_experiment_date(experiment_folder, to_human=True)
    display = exp_date + " " + add_experiment_info(exp_dir)
    note = read_experiment_note(exp_dir)
    if note:
        display = f"{display} — {note}"
    return display


def format_experiment_date(date_str, to_human=True):
    """
    Convert experiment folder name <mmddYYYY_HHMMSS> to human-readable <YYYY/m/d h:m:s AM/PM> and vice versa.
    If to_human is True, convert folder name to human-readable.
    If False, convert human-readable back to folder name.
    """
    if to_human:
        # Folder name to human-readable
        try:
            dt = datetime.strptime(date_str, "%m%d%Y_%H%M%S")
            return dt.strftime("%Y/%-m/%-d %I:%M:%S %p")  # mac/linux
        except Exception:
            try:
                return datetime.strptime(date_str, "%m%d%Y_%H%M%S").strftime("%Y/%#m/%#d %I:%M:%S %p")  # windows
            except Exception:
                return date_str
    else:
        # Human-readable to folder name
        try:
            dt = datetime.strptime(date_str, "%Y/%m/%d %I:%M:%S %p")
            return dt.strftime("%m%d%Y_%H%M%S")
        except Exception:
            # Try to parse with regex fallback
            m = re.match(
                r'(?P<Y>\d{4})/(?P<m>\d{1,2})/(?P<d>\d{1,2})\s+(?P<h>\d{1,2}):(?P<M>\d{2}):(?P<S>\d{2})\s+(?P<ampm>AM|PM)',
                date_str
            )
            if m:
                Y = int(m.group('Y'))
                m_ = int(m.group('m'))
                d_ = int(m.group('d'))
                h  = int(m.group('h'))
                M  = int(m.group('M'))
                S  = int(m.group('S'))
                ampm = m.group('ampm')
                if ampm == 'PM' and h != 12:
                    h += 12
                if ampm == 'AM' and h == 12:
                    h = 0
                dt = datetime(Y, m_, d_, h, M, S)
                return dt.strftime("%m%d%Y_%H%M%S")
            return date_str


def _remove_partial_video_outputs(out_dir, video_filename):
    """Delete the per-track files a cancelled video wrote before it stopped (images
    from segmentation), so a kept run holds only complete videos. Matches only
    `<stem>[.<ext>]_<trackID>[.<ext>]` names so other videos are never touched."""
    stem = os.path.splitext(video_filename)[0]
    pattern = re.compile(rf"^{re.escape(stem)}(\.[A-Za-z0-9]+)?_\d+(\.[A-Za-z0-9]+)?$")
    for sub in ("frames", "bounding_boxes", "masks", "tracking_gifs", "shark_frames"):
        folder = os.path.join(out_dir, sub)
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            if not pattern.match(name):
                continue
            path = os.path.join(folder, name)
            try:
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
            except OSError as e:
                logger.warning(f"Could not remove partial output {path}: {e}")


def write_detections_csv(tracks, output_dir, tracker=None, *, video_path, flight_location,
                         drone_type, altitude, model_path, build_info):
    """Write detection_results/<video>.csv, one row per track (schema 2).

    ``model_path`` (detector weights) and ``build_info`` (``get_build_info()``) are
    recorded as the rows' model_version / app_version provenance."""
    csv_path = os.path.join(output_dir, f'{Path(video_path).name}.csv')
    with open(csv_path, 'w', newline='') as csvfile:
        # 'Length (ft)' is the canonical length every downstream consumer should read:
        # it resolves the precedence manual > SAM at write time (SAM here; the review
        # editor overwrites it with the manual value when a human draws a line). The other
        # length columns are provenance/diagnostics: 'Highest Confidence Length' is the SAM
        # mask measurement; 'Longest Length' is now the bbox estimate at the best-confidence
        # frame (a coarse cross-check), not the old outlier-prone max over every frame.
        fieldnames = ['video_name', 'Flight Location', 'Drone', 'Altitude', 'Track Id', 'Length (ft)',
                    'Highest Conf Timestamp',
                    'Longest Length Timestamp', 'Highest Confidence', 'Average Confidence',
                    'Lowest Confidence', 'Longest Length', 'Highest Confidence Length',
                    'Number of Detections', 'Meets Thresholds', 'Confidence of Longest Length', 'Label',
                    'manual_length_px', 'manual_length_ft'] + rs.REVIEW_COLUMNS
        csv_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        # Provenance: which detector weights and which app build produced these rows.
        model_version = rs.model_version_string(model_path)
        app_version = rs.app_version_string(build_info)
        csv_writer.writeheader()

        for track_id, track in tracks.items():
            meets_thresholds = tracker.is_significant_track(track) if tracker else True

            csv_writer.writerow({
                'video_name': video_path,
                'Flight Location': flight_location,
                'Drone': drone_type,        # persisted so the review editor auto-resolves FOV
                'Altitude': altitude,
                'Track Id': track_id,
                'Length (ft)': track['longest_length'],   # canonical: SAM now, manual overrides in review
                'Highest Conf Timestamp': CustomTracker._format_timestamp(track['best_timestamp']),
                'Longest Length Timestamp': CustomTracker._format_timestamp(track['longest_timestamp']),
                'Highest Confidence': max(track['confidences']),
                'Average Confidence': np.mean(track['confidences']),
                'Lowest Confidence': min(track['confidences']),
                'Longest Length': track['best_length'],   # bbox at best-conf frame (diagnostic, not max)
                'Highest Confidence Length': track['longest_length'], # SAM mask measurement
                'Number of Detections': len(track['confidences']),
                'Meets Thresholds': meets_thresholds,
                'Confidence of Longest Length': track['longest_conf'],
                'manual_length_px': '',
                'manual_length_ft': '',
                # 'Label' + review columns: sub-threshold tracks are kept but labelled
                # rs.LOW_CONFIDENCE_LABEL (not 'Shark'); every row starts 'unreviewed'.
                **rs.new_track_fields(meets_thresholds, model_version, app_version),
            })
        logger.info(f"[csv] wrote {len(tracks)} track(s) -> {csv_path}")
