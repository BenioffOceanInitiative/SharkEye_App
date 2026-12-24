"""Per-track review status and provenance for detection_results CSVs.

Pure Python (no Qt, torch or pandas import) so it can be unit tested on its own.

Why this exists: retraining uses the uploaded labels. Before schema 2 every track was
saved as 'Shark', including tracks below the confidence/min-frames threshold, and
nothing recorded whether a human had checked the label. Training could not tell a
reviewer's label from the model's own guess.

Schema 2 adds these columns to detection_results/<video>.csv (appended after the
existing ones, so readers that look columns up by name keep working):

    review_status   unreviewed | confirmed | relabelled | deleted
    reviewed_at     UTC ISO-8601 time of the last human review action, or empty
    model_label     the label the model assigned when the CSV was written
    model_version   detector weights file name + '@sha256:' + first 12 hex of its hash
    app_version     '<os>@<commit[:12]>' from the bundled version.json, or 'dev'
    schema_version  '2' (empty or missing = a legacy file written before schema 2)

Sub-threshold tracks ('Meets Thresholds' False) are no longer labelled 'Shark': they
get LOW_CONFIDENCE_LABEL and stay 'unreviewed' until a reviewer picks a real label.

Old CSVs (no review columns) stay readable: a missing or unknown review_status reads
as 'unreviewed', and ensure_review_columns() adds the columns before a save.

Only 'confirmed' and 'relabelled' are human-checked (see is_human_checked); training
should use only those rows.
"""

import csv
import hashlib
import logging
import os
from pathlib import Path
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2"

STATUS_UNREVIEWED = "unreviewed"
STATUS_CONFIRMED = "confirmed"
STATUS_RELABELLED = "relabelled"
STATUS_DELETED = "deleted"
REVIEW_STATUSES = (STATUS_UNREVIEWED, STATUS_CONFIRMED, STATUS_RELABELLED, STATUS_DELETED)
HUMAN_CHECKED_STATUSES = (STATUS_CONFIRMED, STATUS_RELABELLED)

# Accepted spellings when reading; written values are always REVIEW_STATUSES.
_STATUS_ALIASES = {
    "relabeled": STATUS_RELABELLED,
    "rejected": STATUS_DELETED,
    "confirm": STATUS_CONFIRMED,
}

MODEL_LABEL_SHARK = "Shark"
# Label for tracks below the significance threshold. Not a real class: the reviewer is
# expected to replace it. Maps to YOLO class 2 ("other") if it is ever exported.
LOW_CONFIDENCE_LABEL = "Low confidence"

REVIEW_COLUMNS = [
    "review_status", "reviewed_at", "model_label",
    "model_version", "app_version", "schema_version",
]

# Folder (inside an experiment) that keeps the CSV rows of tracks a reviewer deleted,
# with review_status 'deleted', so the upload still says which tracks were rejected.
DELETED_TRACKS_DIR = "deleted_tracks"

# Review screen ordering.
ORDER_LOW_CONFIDENCE_FIRST = "low_confidence_first"
ORDER_ORIGINAL = "original"
# Shown as "Order seen in video" (2026-12-24): the stored value is still "original".
ORDER_SEEN_IN_VIDEO = ORDER_ORIGINAL
REVIEW_ORDERS = (ORDER_LOW_CONFIDENCE_FIRST, ORDER_ORIGINAL)
DEFAULT_REVIEW_ORDER = ORDER_LOW_CONFIDENCE_FIRST


def _is_blank(value):
    if value is None:
        return True
    if isinstance(value, float) and value != value:  # NaN, as pandas reads empty cells
        return True
    return str(value).strip() == ""


def utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_review_status(value):
    """Return a valid status for any cell value; missing/unknown -> 'unreviewed'."""
    if _is_blank(value):
        return STATUS_UNREVIEWED
    key = str(value).strip().lower()
    key = _STATUS_ALIASES.get(key, key)
    return key if key in REVIEW_STATUSES else STATUS_UNREVIEWED


def is_human_checked(status):
    return normalize_review_status(status) in HUMAN_CHECKED_STATUSES


def is_low_confidence_label(label):
    return (not _is_blank(label)) and str(label).strip().lower() == LOW_CONFIDENCE_LABEL.lower()


def is_truthy(value):
    """Read a CSV boolean cell ('True', 'false', 1, NaN, ...)."""
    if isinstance(value, bool):
        return value
    if _is_blank(value):
        return False
    return str(value).strip().lower() in ("true", "1", "yes", "y")


def initial_label(meets_thresholds):
    """The label the model writes: 'Shark' only for tracks that pass the thresholds."""
    return MODEL_LABEL_SHARK if is_truthy(meets_thresholds) else LOW_CONFIDENCE_LABEL


def new_track_fields(meets_thresholds, model_version="", app_version=""):
    """Label + review columns for a freshly written track row."""
    label = initial_label(meets_thresholds)
    return {
        "Label": label,
        "review_status": STATUS_UNREVIEWED,
        "reviewed_at": "",
        "model_label": label,
        "model_version": model_version or "",
        "app_version": app_version or "",
        "schema_version": SCHEMA_VERSION,
    }


def status_after_label_change(old_label, new_label):
    """A saved label edit: a different label is 'relabelled', the same one 'confirmed'.
    Leaving (or putting) a track on LOW_CONFIDENCE_LABEL is no decision: 'unreviewed'."""
    old = "" if _is_blank(old_label) else str(old_label).strip()
    new = "" if _is_blank(new_label) else str(new_label).strip()
    if not new or is_low_confidence_label(new):
        return STATUS_UNREVIEWED
    return STATUS_CONFIRMED if old == new else STATUS_RELABELLED


def status_on_confirm_all(current_status, label):
    """'Confirm Detections' accepts what is shown. Unreviewed tracks with a real label
    become 'confirmed'; a track still showing LOW_CONFIDENCE_LABEL has no label to
    accept, so it stays 'unreviewed'. Already reviewed tracks keep their status."""
    status = normalize_review_status(current_status)
    if status != STATUS_UNREVIEWED:
        return status
    if _is_blank(label) or is_low_confidence_label(label):
        return STATUS_UNREVIEWED
    return STATUS_CONFIRMED


def ensure_review_columns(df):
    """Add any missing review column to a pandas DataFrame read from a CSV (in place)
    and make the existing ones plain strings (pandas reads empty cells as NaN floats,
    which a later string assignment would fight). Returns df.

    Legacy rows get review_status 'unreviewed' and an empty schema_version."""
    for col in REVIEW_COLUMNS:
        if col not in df.columns:
            df[col] = STATUS_UNREVIEWED if col == "review_status" else ""
        else:
            df[col] = [("" if _is_blank(v) else str(v)) for v in df[col]]
    df["review_status"] = [normalize_review_status(v) for v in df["review_status"]]
    return df


def mark_rows(df, mask, status, when=None):
    """Set review_status (and reviewed_at) on the rows selected by `mask` (in place)."""
    ensure_review_columns(df)
    df.loc[mask, "review_status"] = status
    df.loc[mask, "reviewed_at"] = when or utc_now_iso()
    return df


def count_unreviewed(statuses):
    return sum(1 for s in statuses if normalize_review_status(s) == STATUS_UNREVIEWED)


def _as_float(value, default=0.0):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return default if f != f else f


def order_review_rows(rows, order=DEFAULT_REVIEW_ORDER, conf_key="confidence"):
    """Return `rows` (dicts, in their original order) in the chosen review order.

    ORDER_LOW_CONFIDENCE_FIRST sorts ascending by row[conf_key] (missing -> 0.0, so it
    sorts first and gets looked at); ties keep the original order (stable sort).
    ORDER_ORIGINAL (or any unknown value) returns the original order."""
    rows = list(rows)
    if order != ORDER_LOW_CONFIDENCE_FIRST:
        return rows
    return sorted(rows, key=lambda r: _as_float(r.get(conf_key)))


def group_review_rows(rows, order=DEFAULT_REVIEW_ORDER, video_key="video_path",
                      conf_key="confidence", id_key="track_id"):
    """Group review rows by video for the Review screen: [(video, [rows]), ...].

    Videos keep the order they first occur in ``rows``; the chosen order applies to
    the sharks WITHIN each video: ORDER_LOW_CONFIDENCE_FIRST as in order_review_rows,
    ORDER_SEEN_IN_VIDEO (stored "original", or any unknown value) by track ID, which
    the tracker assigns in the order tracks first appear (ties keep the row order)."""
    groups = {}
    for row in rows:
        groups.setdefault(row.get(video_key), []).append(row)
    out = []
    for video, video_rows in groups.items():
        if order == ORDER_LOW_CONFIDENCE_FIRST:
            video_rows = order_review_rows(video_rows, order, conf_key=conf_key)
        else:
            video_rows = sorted(video_rows, key=lambda r: _as_float(r.get(id_key)))
        out.append((video, video_rows))
    return out


_MODEL_VERSION_CACHE = {}


def model_version_string(weights_path, hash_len=12):
    """'<file name>@sha256:<first hash_len hex>' of the weights file (cached per path).
    Falls back to the file name alone when the file cannot be read."""
    if not weights_path:
        return ""
    path = os.path.abspath(str(weights_path))
    cached = _MODEL_VERSION_CACHE.get(path)
    if cached is not None:
        return cached
    name = os.path.basename(path)
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        version = f"{name}@sha256:{h.hexdigest()[:hash_len]}"
    except OSError:
        return name  # not cached: the file may appear later (download)
    _MODEL_VERSION_CACHE[path] = version
    return version


def app_version_string(build_info):
    """'<os>@<commit[:12]>' from get_build_info()'s dict, or 'dev' for unstamped runs."""
    if isinstance(build_info, dict) and build_info.get("commit"):
        commit = str(build_info["commit"])[:12]
        os_name = build_info.get("os")
        return f"{os_name}@{commit}" if os_name else commit
    return "dev"


# --- experiment-folder helpers (pandas is imported lazily) -------------------------

def confirm_unreviewed_tracks(experiment_dir, when=None):
    """Mark every unreviewed track in an experiment's detection_results CSVs as
    'confirmed' (status_on_confirm_all: low-confidence tracks stay unreviewed).
    Adds the review columns to legacy CSVs. Returns the number of tracks confirmed."""
    import pandas as pd
    det_dir = Path(experiment_dir) / "detection_results"
    if not det_dir.is_dir():
        return 0
    when = when or utc_now_iso()
    total = 0
    for csv_path in sorted(det_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        ensure_review_columns(df)
        labels = df['Label'] if 'Label' in df.columns else [""] * len(df)
        new_status = [status_on_confirm_all(st, lb) for st, lb in zip(df['review_status'], labels)]
        mask = pd.Series([a != b for a, b in zip(new_status, df['review_status'])], index=df.index)
        if mask.any():
            mark_rows(df, mask, STATUS_CONFIRMED, when)
            df.to_csv(csv_path, index=False)
            total += int(mask.sum())
    return total


def archive_deleted_track(experiment_dir, csv_name, track_id, when=None):
    """Copy a track's row from detection_results/<csv_name> into
    <DELETED_TRACKS_DIR>/<csv_name> with review_status 'deleted' (appending to the
    rows already there). Returns True if a row was archived."""
    import pandas as pd
    src = Path(experiment_dir) / "detection_results" / csv_name
    if not src.exists():
        return False
    df = pd.read_csv(src)
    if 'Track Id' not in df.columns:
        return False
    mask = df['Track Id'].astype(int) == int(track_id)
    if not mask.any():
        return False
    rows = df[mask].copy()
    mark_rows(rows, rows.index, STATUS_DELETED, when)
    out_dir = Path(experiment_dir) / DELETED_TRACKS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / csv_name
    if out.exists():
        try:
            prev = pd.read_csv(out)
            prev = prev[prev['Track Id'].astype(int) != int(track_id)]
            rows = pd.concat([ensure_review_columns(prev), rows], ignore_index=True)
        except Exception as e:
            logger.warning(f"[review] could not merge {out}, rewriting it: {e}")
    rows.to_csv(out, index=False)
    return True


def review_rows_by_track(experiment_dir):
    """{(video_base, track_id): (label, review_status)} from detection_results and
    deleted_tracks CSVs (a deleted row wins over a live one with the same id)."""
    result = {}
    for folder in ("detection_results", DELETED_TRACKS_DIR):
        d = os.path.join(experiment_dir, folder)
        if not os.path.isdir(d):
            continue
        for csv_name in os.listdir(d):
            if not csv_name.lower().endswith(".csv"):
                continue
            video_base = csv_name[:-4]
            try:
                with open(os.path.join(d, csv_name), newline="") as f:
                    rows = list(csv.DictReader(f))
            except Exception as e:
                logger.warning(f"[review] could not read {csv_name}: {e}")
                continue
            for row in rows:
                track_id = (row.get("Track Id") or "").strip()
                if track_id:
                    result[(video_base, track_id)] = (
                        row.get("Label"), normalize_review_status(row.get("review_status")))
    return result
