"""The app's persistent preferences: one key/default table and one typed accessor.

Every preference lives in ``QSettings("BOSL", "SharkEye_App")``; ``open_store()`` is the
only place that store is constructed. ``AppSettings`` wraps it (or any object with
QSettings' ``value``/``setValue``, e.g. a dict-backed fake in tests) and gives each key
a typed property. Values are stored exactly as before this module existed (the same
keys, the same string forms: "0.40", "5", "true"/"false", "1"/"0", JSON), so an existing
user's settings read the same.

``get(key)`` returns the stored value, or the table default when the key is absent:
the same as the old ``settings.value(key, default)`` calls.

Qt is imported lazily (in ``open_store``), so headless code can import this module.
"""
import json

from sharkeye.config import DEFAULT_ANNOTATION_COLOR, DEFAULT_PLAYBACK_SPEED
from sharkeye.domain.drones import DEFAULT_DRONE_SETTINGS
from sharkeye.domain.labels import DEFAULT_DETECTION_LABELS

ORGANIZATION = "BOSL"
APPLICATION = "SharkEye_App"


class Key:
    """Every settings key, by name."""
    DRONE_SETTINGS = "drone_settings"                 # JSON {drone: {"Resolution": {"(w, h)": fov_rad}}}
    CONFIDENCE_THRESHOLD = "confidence_threshold"     # "0.40"
    MIN_FRAMES = "min_frames"                         # "5"
    PLAYBACK_MIN_FRAMES = "playback_min_frames"       # "5"
    PLAYBACK_SPEED = "playback_speed"                 # "0.5"
    ENABLE_AUTO_UPLOAD = "enable_auto_upload"         # "true" | "false"
    IGNORE_UPDATE = "ignore_update"                   # "true" | "false"
    DETECTION_LABELS = "detection_labels"             # JSON list of str
    ANNOTATION_COLOR = "annotation_color"             # "r,g,b"
    BOX_THICKNESS = "box_thickness"                   # "2"
    TEXT_THICKNESS = "text_thickness"                 # "2"
    TEXT_SCALE = "text_scale"                         # "2.0"
    PROCESSING_DEVICE = "processing_device"           # auto | mps | cpu (device_select.py)
    MPS_PROBE_RESULT = "mps_probe_result"             # JSON (device_select.py)
    LAST_DRONE_TYPE = "last_drone_type"
    LAST_FLIGHT_LOCATION = "last_flight_location"
    REVIEW_ORDER = "review_order"                     # review_status.ORDER_*
    REVIEW_SHOW_BOXES = "review_show_boxes"           # "1" | "0"
    REVIEW_SHOW_CONFIDENCE = "review_show_confidence"  # "1" | "0"
    TUTORIAL_COMPLETED = "tutorial_completed"         # "true" | "false"
    REVIEW_BOX_COLOR = "review_box_color"             # legacy (overlay-only colour); only removed
    WINDOW_GEOMETRY = "window/geometry"               # QByteArray
    REVIEW_SPLITTER = "window/review_splitter"        # QByteArray


def _review_order_default():
    import review_status as rs
    return rs.DEFAULT_REVIEW_ORDER


# The one key -> default table, in stored (string) form. None = no default (absent).
# A callable is evaluated on use (keeps review_status out of this module's import).
DEFAULTS = {
    Key.DRONE_SETTINGS: lambda: json.dumps(DEFAULT_DRONE_SETTINGS),
    Key.CONFIDENCE_THRESHOLD: "0.40",
    Key.MIN_FRAMES: "5",
    Key.PLAYBACK_MIN_FRAMES: "5",
    Key.PLAYBACK_SPEED: str(DEFAULT_PLAYBACK_SPEED),
    Key.ENABLE_AUTO_UPLOAD: "false",
    Key.IGNORE_UPDATE: "false",
    Key.DETECTION_LABELS: lambda: json.dumps(list(DEFAULT_DETECTION_LABELS)),
    Key.ANNOTATION_COLOR: ",".join(str(c) for c in DEFAULT_ANNOTATION_COLOR),
    Key.BOX_THICKNESS: "2",
    Key.TEXT_THICKNESS: "2",
    Key.TEXT_SCALE: "2.0",
    Key.PROCESSING_DEVICE: "auto",
    Key.MPS_PROBE_RESULT: None,
    Key.LAST_DRONE_TYPE: None,
    Key.LAST_FLIGHT_LOCATION: None,
    Key.REVIEW_ORDER: _review_order_default,
    Key.REVIEW_SHOW_BOXES: "1",
    Key.REVIEW_SHOW_CONFIDENCE: "1",
    Key.TUTORIAL_COMPLETED: "false",
    Key.REVIEW_BOX_COLOR: None,
    Key.WINDOW_GEOMETRY: None,
    Key.REVIEW_SPLITTER: None,
}

# Keys written on first launch when missing or empty (what ensure_app_settings seeds).
SEEDED_KEYS = (
    Key.DRONE_SETTINGS, Key.CONFIDENCE_THRESHOLD, Key.MIN_FRAMES, Key.PLAYBACK_MIN_FRAMES,
    Key.PLAYBACK_SPEED, Key.ENABLE_AUTO_UPLOAD, Key.IGNORE_UPDATE, Key.DETECTION_LABELS,
)


def default(key):
    """The table default for ``key`` in stored form (None if it has none)."""
    d = DEFAULTS[key]
    return d() if callable(d) else d


def open_store():
    """The app's QSettings store. The only place it is constructed.

    Looks QSettings up on ``PyQt6.QtCore`` at call time, so a test that redirects it
    (tests/qt_isolation.py) is honoured."""
    from PyQt6 import QtCore
    return QtCore.QSettings(ORGANIZATION, APPLICATION)


def _is_true(value):
    return str(value).lower() == "true"


class AppSettings:
    """Typed access to the app's preferences over one store."""

    def __init__(self, store=None):
        self.store = open_store() if store is None else store

    @classmethod
    def wrap(cls, obj=None):
        """``obj`` itself if it is an AppSettings, else an AppSettings over it (or over
        the app store when ``obj`` is None)."""
        return obj if isinstance(obj, cls) else cls(obj)

    # ---- raw access ---------------------------------------------------------------
    def get(self, key):
        """The stored value, or the table default when the key is absent."""
        return self.store.value(key, default(key))

    def set(self, key, value):
        self.store.setValue(key, value)

    def stored(self, key):
        """The stored value with no default (None when absent)."""
        return self.store.value(key)

    def reset(self, key):
        """Write the table default for ``key``."""
        self.set(key, default(key))

    def remove(self, key):
        self.store.remove(key)

    def sync(self):
        if hasattr(self.store, "sync"):
            self.store.sync()

    # QSettings-compatible pass-throughs, so an AppSettings can be handed to code that
    # still expects a QSettings-like object.
    def value(self, key, defaultValue=None):
        return self.store.value(key, defaultValue)

    def setValue(self, key, value):
        self.store.setValue(key, value)

    # ---- first launch -------------------------------------------------------------
    def seed_defaults(self):
        """Write the default of every seeded key that is missing or empty."""
        for key in SEEDED_KEYS:
            if not self.store.value(key):
                self.store.setValue(key, default(key))
        return self

    # ---- detection ----------------------------------------------------------------
    @property
    def confidence_threshold(self):
        return float(self.get(Key.CONFIDENCE_THRESHOLD))

    @property
    def min_frames(self):
        return int(self.get(Key.MIN_FRAMES))

    def set_detection_thresholds(self, confidence, min_frames):
        self.set(Key.CONFIDENCE_THRESHOLD, f"{float(confidence):.2f}")
        self.set(Key.MIN_FRAMES, str(int(min_frames)))

    # ---- playback -----------------------------------------------------------------
    @property
    def playback_min_frames(self):
        return int(self.get(Key.PLAYBACK_MIN_FRAMES))

    @playback_min_frames.setter
    def playback_min_frames(self, value):
        self.set(Key.PLAYBACK_MIN_FRAMES, str(int(value)))

    @property
    def playback_speed(self):
        return float(self.get(Key.PLAYBACK_SPEED))

    @playback_speed.setter
    def playback_speed(self, value):
        self.set(Key.PLAYBACK_SPEED, str(value))

    # ---- cloud / updates ----------------------------------------------------------
    @property
    def enable_auto_upload(self):
        return _is_true(self.get(Key.ENABLE_AUTO_UPLOAD))

    @enable_auto_upload.setter
    def enable_auto_upload(self, on):
        self.set(Key.ENABLE_AUTO_UPLOAD, "true" if on else "false")

    @property
    def ignore_update(self):
        return _is_true(self.get(Key.IGNORE_UPDATE))

    @ignore_update.setter
    def ignore_update(self, on):
        self.set(Key.IGNORE_UPDATE, "true" if on else "false")

    # ---- labels and drones --------------------------------------------------------
    @property
    def detection_labels(self):
        """The saved label list, or a fresh copy of the defaults when unset or invalid."""
        value = self.stored(Key.DETECTION_LABELS)
        if not value:
            return list(DEFAULT_DETECTION_LABELS)
        try:
            labels = json.loads(value)
            if isinstance(labels, list) and labels and all(isinstance(x, str) for x in labels):
                return labels
        except (json.JSONDecodeError, TypeError):
            pass
        return list(DEFAULT_DETECTION_LABELS)

    @detection_labels.setter
    def detection_labels(self, labels):
        self.set(Key.DETECTION_LABELS, json.dumps(labels))

    @property
    def drone_settings(self):
        """The drone map, seeding the defaults first if it is missing."""
        if not self.stored(Key.DRONE_SETTINGS):
            self.set(Key.DRONE_SETTINGS, default(Key.DRONE_SETTINGS))
        return json.loads(self.stored(Key.DRONE_SETTINGS))

    @drone_settings.setter
    def drone_settings(self, value):
        self.set(Key.DRONE_SETTINGS, json.dumps(value))

    @property
    def last_drone_type(self):
        return self.stored(Key.LAST_DRONE_TYPE)

    @last_drone_type.setter
    def last_drone_type(self, value):
        self.set(Key.LAST_DRONE_TYPE, value)

    @property
    def last_flight_location(self):
        return self.stored(Key.LAST_FLIGHT_LOCATION)

    @last_flight_location.setter
    def last_flight_location(self, value):
        self.set(Key.LAST_FLIGHT_LOCATION, value)

    # ---- annotation style ---------------------------------------------------------
    @property
    def annotation_color(self):
        """(r, g, b); the default when the stored value is not three integers."""
        color_str = str(self.get(Key.ANNOTATION_COLOR) or "")
        try:
            color = tuple(int(c.strip()) for c in color_str.split(","))
            if len(color) != 3:
                color = DEFAULT_ANNOTATION_COLOR
        except ValueError:
            color = DEFAULT_ANNOTATION_COLOR
        return color

    @property
    def box_thickness(self):
        return int(self.get(Key.BOX_THICKNESS))

    @property
    def text_thickness(self):
        return int(self.get(Key.TEXT_THICKNESS))

    @property
    def text_scale(self):
        return float(self.get(Key.TEXT_SCALE))

    def set_annotation_style(self, color, box_thickness, text_thickness, text_scale):
        """``color`` is the stored "r,g,b" string; the rest are numbers."""
        self.set(Key.ANNOTATION_COLOR, color)
        self.set(Key.BOX_THICKNESS, str(box_thickness))
        self.set(Key.TEXT_THICKNESS, str(text_thickness))
        self.set(Key.TEXT_SCALE, str(text_scale))

    # ---- processing device --------------------------------------------------------
    @property
    def processing_device(self):
        return str(self.get(Key.PROCESSING_DEVICE) or "auto")

    @processing_device.setter
    def processing_device(self, value):
        self.set(Key.PROCESSING_DEVICE, value)

    # ---- review screen ------------------------------------------------------------
    @property
    def review_order(self):
        return self.get(Key.REVIEW_ORDER)

    @review_order.setter
    def review_order(self, value):
        self.set(Key.REVIEW_ORDER, value)

    @property
    def review_show_boxes(self):
        return self.get(Key.REVIEW_SHOW_BOXES) == "1"

    @review_show_boxes.setter
    def review_show_boxes(self, on):
        self.set(Key.REVIEW_SHOW_BOXES, "1" if on else "0")

    @property
    def review_show_confidence(self):
        return self.get(Key.REVIEW_SHOW_CONFIDENCE) == "1"

    @review_show_confidence.setter
    def review_show_confidence(self, on):
        self.set(Key.REVIEW_SHOW_CONFIDENCE, "1" if on else "0")

    # ---- tutorial -----------------------------------------------------------------
    @property
    def tutorial_completed(self):
        return _is_true(self.get(Key.TUTORIAL_COMPLETED))

    def mark_tutorial_completed(self):
        self.set(Key.TUTORIAL_COMPLETED, "true")

    # ---- window state -------------------------------------------------------------
    @property
    def window_geometry(self):
        return self.stored(Key.WINDOW_GEOMETRY)

    @window_geometry.setter
    def window_geometry(self, value):
        self.set(Key.WINDOW_GEOMETRY, value)

    @property
    def review_splitter_state(self):
        return self.stored(Key.REVIEW_SPLITTER)

    @review_splitter_state.setter
    def review_splitter_state(self, value):
        self.set(Key.REVIEW_SPLITTER, value)


# ---- function helpers (the pre-AppSettings API, kept for existing callers) ---------
def ensure_app_settings(settings_obj=None):
    """Seed defaults when missing (fresh CI runners, first launch, etc.).

    Returns ``settings_obj`` itself when one is given (any QSettings-like store or an
    AppSettings), else a new AppSettings over the app store."""
    if settings_obj is None:
        return AppSettings().seed_defaults()
    AppSettings.wrap(settings_obj).seed_defaults()
    return settings_obj


def get_drone_settings_dict(settings_obj=None):
    """Return the drone settings dict, seeding defaults if needed."""
    settings_obj = ensure_app_settings(settings_obj)
    return json.loads(AppSettings.wrap(settings_obj).stored(Key.DRONE_SETTINGS))


def get_detection_labels(settings_obj):
    return AppSettings.wrap(settings_obj).detection_labels


def save_detection_labels(settings_obj, labels):
    AppSettings.wrap(settings_obj).detection_labels = labels
