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


# The detection CSV's columns. 'Length (ft)' is the canonical length every downstream
# consumer should read: it resolves the precedence manual > SAM at write time (SAM here;
# the review editor overwrites it with the manual value when a human draws a line). The
# other length columns are provenance/diagnostics: 'Highest Confidence Length' is the SAM
# mask measurement; 'Longest Length' is the bbox estimate at the best-confidence frame (a
# coarse cross-check), not the old outlier-prone max over every frame.
DETECTION_CSV_FIELDS = ['video_name', 'Flight Location', 'Drone', 'Altitude', 'Track Id',
                        'Length (ft)', 'Highest Conf Timestamp',
                        'Longest Length Timestamp', 'Highest Confidence', 'Average Confidence',
                        'Lowest Confidence', 'Longest Length', 'Highest Confidence Length',
                        'Number of Detections', 'Meets Thresholds', 'Confidence of Longest Length',
                        'Label', 'manual_length_px', 'manual_length_ft'] + rs.REVIEW_COLUMNS


def detection_rows(tracks, tracker=None, *, video_path, flight_location, drone_type, altitude,
                   model_path, build_info):
    """One detection-CSV row (a dict over DETECTION_CSV_FIELDS) per track, in order.

    ``model_path`` (detector weights) and ``build_info`` (``get_build_info()``) are
    recorded as the rows' model_version / app_version provenance. Used by the GUI's
    per-video CSV and the headless batch's output.csv, so both carry the same columns."""
    # Provenance: which detector weights and which app build produced these rows.
    model_version = rs.model_version_string(model_path)
    app_version = rs.app_version_string(build_info)
    rows = []
    for track_id, track in tracks.items():
        meets_thresholds = tracker.is_significant_track(track) if tracker else True
        rows.append({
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
    return rows


def write_detection_rows(rows, csv_path):
    """Write ``rows`` (from detection_rows) to ``csv_path`` with the detection header."""
    with open(csv_path, 'w', newline='') as csvfile:
        csv_writer = csv.DictWriter(csvfile, fieldnames=DETECTION_CSV_FIELDS)
        csv_writer.writeheader()
        csv_writer.writerows(rows)


def write_detections_csv(tracks, output_dir, tracker=None, *, video_path, flight_location,
                         drone_type, altitude, model_path, build_info):
    """Write detection_results/<video>.csv, one row per track (schema 2); returns the rows.

    ``model_path`` (detector weights) and ``build_info`` (``get_build_info()``) are
    recorded as the rows' model_version / app_version provenance."""
    csv_path = os.path.join(output_dir, f'{Path(video_path).name}.csv')
    rows = detection_rows(tracks, tracker, video_path=video_path,
                          flight_location=flight_location, drone_type=drone_type,
                          altitude=altitude, model_path=model_path, build_info=build_info)
    write_detection_rows(rows, csv_path)
    logger.info(f"[csv] wrote {len(tracks)} track(s) -> {csv_path}")
    return rows


# --- ExperimentStore -------------------------------------------------------------

DETECTION_RESULTS_DIR = "detection_results"

# set_track_label outcomes (MainWindow turns them into its failure messages).
LABEL_SAVED = "saved"
LABEL_MISSING_CSV = "missing_csv"
LABEL_MISSING_COLUMNS = "missing_columns"
LABEL_TRACK_NOT_FOUND = "track_not_found"


def detection_results_dir(output_dir):
    """``<output_dir>/detection_results`` as a string (the worker's os.path form)."""
    return os.path.join(output_dir, DETECTION_RESULTS_DIR)


class ExperimentStore:
    """Every read and write of an experiment's files under one results root
    (``results/<MMDDYYYY_HHMMSS>/...``): the detection CSVs, deleted_tracks, notes and
    the per-track image/clip folders. No Qt and no dialogs: callers keep the UI and
    turn the return values or exceptions into messages.

    Detection CSVs are read with plain ``pd.read_csv``, so legacy CSVs without the
    schema-2 review columns read as they always did (``rs.normalize_review_status``
    treats the missing column as 'unreviewed'). Writes use ``to_csv(index=False)``.
    """

    def __init__(self, root):
        self.root = Path(root)

    @classmethod
    def for_dir(cls, experiment_dir):
        """(store, experiment name) for a full experiment folder path."""
        p = Path(experiment_dir)
        return cls(p.parent), p.name

    # -- paths --------------------------------------------------------------------
    def list_experiments(self):
        """Experiment folder names, newest first: a <mmddYYYY_HHMMSS> name and a
        non-empty detection_results folder. Raises if the root is missing."""
        return [name for name in sorted(os.listdir(self.root), reverse=True)
                if validate_experiment_date(name)
                and validate_experiment_folder(self.experiment_dir(name))]

    def experiment_dir(self, experiment) -> Path:
        return self.root / str(experiment)

    def subdir(self, experiment, name) -> Path:
        """A per-experiment folder: frames, masks, tracking_gifs, shark_frames, ..."""
        return self.experiment_dir(experiment) / name

    def detection_dir(self, experiment) -> Path:
        return self.subdir(experiment, DETECTION_RESULTS_DIR)

    def detection_csv_path(self, experiment, csv_name) -> Path:
        return self.detection_dir(experiment) / csv_name

    def list_detection_csvs(self, experiment):
        """Sorted paths of the experiment's detection CSVs ('.csv', any case).
        Raises FileNotFoundError when detection_results is missing; callers that
        tolerate that check ``detection_dir(...).is_dir()`` first."""
        det_dir = self.detection_dir(experiment)
        return [det_dir / name for name in sorted(os.listdir(det_dir))
                if name.lower().endswith(".csv")]

    # -- detection CSVs -------------------------------------------------------------
    @staticmethod
    def read_csv(csv_path):
        import pandas as pd
        return pd.read_csv(csv_path)

    def read_detections(self, experiment, csv_name):
        return self.read_csv(self.detection_csv_path(experiment, csv_name))

    def write_detections(self, experiment, csv_name, df):
        df.to_csv(self.detection_csv_path(experiment, csv_name), index=False)

    def count_tracks(self, experiment):
        """(rows across every detection CSV, whether every CSV could be read).
        An unreadable CSV makes the count a lower bound."""
        det_dir = self.detection_dir(experiment)
        total, reliable = 0, True
        if det_dir.exists():
            for csv_file in self.list_detection_csvs(experiment):
                try:
                    total += len(self.read_csv(csv_file))
                except Exception as e:
                    # A CSV we can't read (corrupt / locked) means the count is a
                    # lower bound. Deleting the whole experiment on an undercount
                    # would wipe other videos' results, so mark the count untrusted
                    # and fall through to per-track deletion instead.
                    logger.warning(f"Could not read {csv_file} while counting tracks; "
                                   f"will not delete whole experiment: {e}")
                    reliable = False
        return total, reliable

    def track_drone_altitude(self, experiment, csv_name, track_id):
        """(drone or None, altitude float or None) recorded for a track. Legacy CSVs
        without the Drone/Altitude columns, a missing CSV or any error give (None, None)."""
        from sharkeye.formatting import _csv_value_is_empty
        try:
            csv_path = self.detection_csv_path(experiment, csv_name)
            if not csv_path.exists():
                return (None, None)
            df = self.read_csv(csv_path)
            m = df["Track Id"].astype(int) == int(track_id)
            if not m.any():
                return (None, None)
            rowdata = df[m].iloc[0]
            drone = rowdata["Drone"] if "Drone" in df.columns else None
            alt = rowdata["Altitude"] if "Altitude" in df.columns else None
            drone = str(drone) if not _csv_value_is_empty(drone) else None
            try:
                alt = float(alt) if not _csv_value_is_empty(alt) else None
            except (TypeError, ValueError):
                alt = None
            return (drone, alt)
        except Exception:
            return (None, None)

    def set_manual_length(self, experiment, csv_name, track_id, length_px, length_ft):
        """Store a manual line length on a track's row and re-resolve the canonical
        'Length (ft)' (manual > SAM). Raises FileNotFoundError / ValueError / IO errors."""
        csv_path = self.detection_csv_path(experiment, csv_name)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        df = self.read_csv(csv_path)
        # An all-blank column reads back as float64 (all-NaN), and pandas then rejects a
        # "" write into it ("Invalid value '' for dtype 'float64'"). Coerce the columns we
        # touch to object dtype so both blanks and floats are accepted.
        for col in ("manual_length_px", "manual_length_ft", "Length (ft)"):
            if col not in df.columns:
                df[col] = ""
            df[col] = df[col].astype(object)

        mask = df["Track Id"].astype(int) == int(track_id)
        if not mask.any():
            raise ValueError(f"Track {track_id} not found in {csv_path}")

        df.loc[mask, "manual_length_px"] = length_px
        df.loc[mask, "manual_length_ft"] = length_ft if length_ft is not None else ""
        # Re-resolve the canonical 'Length (ft)' with precedence manual > SAM, so every
        # CSV consumer gets the human's correction without reimplementing the fallback.
        if length_ft is not None:
            df.loc[mask, "Length (ft)"] = length_ft
        elif "Highest Confidence Length" in df.columns:
            df.loc[mask, "Length (ft)"] = df.loc[mask, "Highest Confidence Length"]
        df.to_csv(csv_path, index=False)

    def set_track_label(self, experiment, csv_name, track_id, new_label):
        """Save a reviewer's label on a track's rows and record the review status
        (a new label is 'relabelled'; the label already saved counts as 'confirmed').
        Returns (outcome, csv_path), outcome one of the LABEL_* constants. Other
        errors (unreadable CSV, bad track id) raise."""
        csv_path = self.detection_csv_path(experiment, csv_name)
        if not csv_path.exists():
            return LABEL_MISSING_CSV, csv_path

        df = self.read_csv(csv_path)
        if 'Track Id' not in df.columns or 'Label' not in df.columns:
            return LABEL_MISSING_COLUMNS, csv_path

        # Update all rows matching this track id (normally one)
        mask = df['Track Id'].astype(int) == int(track_id)
        if not mask.any():
            return LABEL_TRACK_NOT_FOUND, csv_path
        old_label = df.loc[mask, 'Label'].iloc[0]
        df['Label'] = df['Label'].astype(object)
        rs.mark_rows(df, mask, rs.status_after_label_change(old_label, new_label))
        df.loc[mask, 'Label'] = new_label
        df.to_csv(csv_path, index=False)
        return LABEL_SAVED, csv_path

    def confirm_unreviewed_tracks(self, experiment):
        """Mark the experiment's unreviewed tracks 'confirmed' (see rs.confirm_unreviewed_tracks)."""
        return rs.confirm_unreviewed_tracks(self.experiment_dir(experiment))

    # -- deleting a track -------------------------------------------------------------
    def delete_track(self, experiment, csv_name, track_id):
        """Delete a track's files and CSV row; its row is kept in deleted_tracks/.

        When it is the last track of the whole experiment (and every CSV could be
        counted), the experiment folder is removed instead. Returns True when the
        experiment folder was removed, False when only the track was."""
        exp_dir = self.experiment_dir(experiment)

        # Only wipe the entire experiment when we're certain the track being deleted
        # is genuinely the last one across every video in it.
        total_tracks, count_reliable = self.count_tracks(experiment)
        if count_reliable and total_tracks == 1:
            try:
                shutil.rmtree(exp_dir)
                logger.info(f"Deleted experiment directory: {exp_dir}")
                return True
            except Exception as e:
                logger.error(f"Error deleting experiment directory {exp_dir}: {e}")

        # Delete track-specific files
        deleted_files = 0
        for folder in ("bounding_boxes", "frames", "masks", "tracking_gifs"):
            folder_path = exp_dir / folder
            pattern = f"{Path(csv_name).stem}_{track_id}.*"
            for file in folder_path.glob(pattern):
                try:
                    file.unlink()
                    deleted_files += 1
                except Exception as e:
                    logger.error(f"Error deleting {file}: {e}")
        logger.info(f"Deleted track {track_id} from {csv_name} ({deleted_files} files removed)")

        # Remove row from CSV in detection_results
        csv_path = self.detection_csv_path(experiment, csv_name)
        if csv_path.exists():
            # Keep the deleted row (review_status 'deleted') so the upload still tells
            # training this track was rejected by a reviewer. Its shark_frames stay too.
            try:
                rs.archive_deleted_track(exp_dir, csv_name, track_id)
            except Exception as e:
                logger.error(f"Could not record deleted track {track_id} from {csv_name}: {e}")
            try:
                df = self.read_csv(csv_path)
                if len(df) == 1:
                    logger.info(f"Removing last detection for video. Deleting CSV")
                    csv_path.unlink()
                else:
                    df = df[df['Track Id'].astype(int) != int(track_id)]
                    df.to_csv(csv_path, index=False)
                    logger.info(f"Removed track {track_id} from {csv_path}")
            except Exception as e:
                logger.error(f"Error updating CSV {csv_path}: {e}")
        return False

    def read_deleted_tracks(self, experiment, csv_name):
        """The archived rows of tracks deleted from ``csv_name`` (empty frame if none)."""
        import pandas as pd
        path = self.subdir(experiment, rs.DELETED_TRACKS_DIR) / csv_name
        return pd.read_csv(path) if path.exists() else pd.DataFrame()

    # -- notes ---------------------------------------------------------------------------
    def read_note(self, experiment) -> str:
        return read_experiment_note(self.experiment_dir(experiment))

    def write_note(self, experiment, note) -> None:
        write_experiment_note(self.experiment_dir(experiment), note)

    def display_name(self, experiment) -> str:
        return build_experiment_display_name(str(experiment), self.experiment_dir(experiment))
