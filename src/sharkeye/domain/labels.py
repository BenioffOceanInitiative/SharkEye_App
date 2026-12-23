"""Detection labels and the fixed YOLO class map (moved verbatim from sharkeye_app.py)."""


DEFAULT_DETECTION_LABELS = [
    "Shark", "Kelp", "Dolphin", "Surfer", "Boat", "Bird", "Duplicate", "Glare", "None", "Other"
]


# --- YOLO annotation format ---------------------------------------------------
# Detections are stored on disk as YOLO — the single format for the review overlay,
# the upload, and retraining. Each sampled frame gets a `frame_<NNNN>.txt` with a
# line "class cx cy w h" (normalized 0-1, so it survives the <=1080p downscale at
# upload), alongside a `meta.json` holding the per-frame data YOLO can't carry
# (confidence, length, timestamp, length-source frame). The class map is fixed:
# Shark -> 0, Kelp -> 1, everything else -> 2.
YOLO_CLASS_NAMES = ["shark", "kelp", "other"]


def label_to_yolo_class(label):
    """Map a review label to its YOLO class id (Shark->0, Kelp->1, everything else->2)."""
    key = (label or "").strip().lower()
    if key == "shark":
        return 0
    if key == "kelp":
        return 1
    return 2
