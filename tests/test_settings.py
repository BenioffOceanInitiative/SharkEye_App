"""AppSettings (src/sharkeye/settings.py): the key/default table, typed access, and
compatibility with settings written by earlier versions of the app.

Refactor step 2 replaced the raw ``QSettings("BOSL", "SharkEye_App")`` + string-key
calls with ``AppSettings``. These tests pin that the stored form did not change:

* ``DictStoreTest`` (no Qt): the defaults equal what the old ``ensure_app_settings``
  seeded, and every typed setter writes the exact string the old code wrote.
* ``LegacyIniTest`` (PyQt6 only, no window): an .ini written the old way reads the same
  through AppSettings as through the old expressions, value by value, and what
  AppSettings writes reads the same through the old expressions.
* ``ResolutionKeyTest``: ``parse_resolution_key`` equals the ``eval`` it replaced on
  every real key, and refuses anything that is not a resolution.
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import qt_isolation  # noqa: E402
from sharkeye import settings as st  # noqa: E402
from sharkeye.domain.drones import (DEFAULT_DRONE_SETTINGS, parse_resolution_key,  # noqa: E402
                                    resolution_key)
from sharkeye.domain.labels import DEFAULT_DETECTION_LABELS  # noqa: E402
from sharkeye.settings import AppSettings, Key  # noqa: E402

# What ensure_app_settings seeded before step 2, copied from the old code.
OLD_SEEDED = {
    "drone_settings": json.dumps(DEFAULT_DRONE_SETTINGS),
    "confidence_threshold": "0.40",
    "min_frames": "5",
    "playback_min_frames": "5",
    "playback_speed": "0.5",
    "enable_auto_upload": "false",
    "ignore_update": "false",
    "detection_labels": json.dumps(list(DEFAULT_DETECTION_LABELS)),
}


class DictStore:
    def __init__(self, **values):
        self.values = dict(values)

    def value(self, key, default=None):
        return self.values.get(key, default)

    def setValue(self, key, value):
        self.values[key] = value

    def remove(self, key):
        self.values.pop(key, None)


class DictStoreTest(unittest.TestCase):
    def test_seed_matches_old_ensure_app_settings(self):
        store = DictStore()
        AppSettings(store).seed_defaults()
        self.assertEqual(store.values, OLD_SEEDED)
        # The helper keeps its old contract: returns the object it was given.
        s2 = DictStore()
        self.assertIs(st.ensure_app_settings(s2), s2)
        self.assertEqual(s2.values, OLD_SEEDED)

    def test_seed_keeps_existing_and_fills_empty(self):
        store = DictStore(confidence_threshold="0.7", min_frames="", last_drone_type="X")
        AppSettings(store).seed_defaults()
        self.assertEqual(store.values["confidence_threshold"], "0.7")
        self.assertEqual(store.values["min_frames"], "5")  # empty counts as missing, as before
        self.assertEqual(store.values["last_drone_type"], "X")

    def test_defaults_round_trip(self):
        """Every typed getter on an empty store gives the table default, and writing
        that value back stores the same string."""
        s = AppSettings(DictStore())
        self.assertEqual(s.confidence_threshold, 0.40)
        self.assertEqual(s.min_frames, 5)
        self.assertEqual(s.playback_min_frames, 5)
        self.assertEqual(s.playback_speed, 0.5)
        self.assertFalse(s.enable_auto_upload)
        self.assertFalse(s.ignore_update)
        self.assertEqual(s.detection_labels, DEFAULT_DETECTION_LABELS)
        self.assertEqual(s.annotation_color, (255, 96, 31))
        self.assertEqual((s.box_thickness, s.text_thickness, s.text_scale), (2, 2, 2.0))
        self.assertEqual(s.processing_device, "auto")
        self.assertIsNone(s.last_drone_type)
        self.assertIsNone(s.last_flight_location)
        import review_status as rs
        self.assertEqual(s.review_order, rs.DEFAULT_REVIEW_ORDER)
        self.assertTrue(s.review_show_boxes)
        self.assertTrue(s.review_show_confidence)
        self.assertFalse(s.tutorial_completed)
        self.assertIsNone(s.window_geometry)
        self.assertIsNone(s.review_splitter_state)
        self.assertEqual(s.drone_settings, DEFAULT_DRONE_SETTINGS)  # seeds it
        self.assertEqual(s.store.values["drone_settings"], OLD_SEEDED["drone_settings"])

        for key in st.DEFAULTS:
            d = st.default(key)
            if d is None:
                continue
            s.reset(key)
            with self.subTest(key=key):
                self.assertEqual(s.store.values[key], d)
                self.assertEqual(s.get(key), d)

    def test_setters_write_the_old_strings(self):
        s = AppSettings(DictStore())
        v = s.store.values
        s.playback_min_frames = 7
        s.playback_speed = 1.0
        s.enable_auto_upload = True
        s.ignore_update = True
        s.review_show_boxes = False
        s.review_show_confidence = True
        s.mark_tutorial_completed()
        s.detection_labels = ["A", "B"]
        s.last_drone_type = "Air 2S"
        s.processing_device = "cpu"
        self.assertEqual(
            {k: v[k] for k in ("playback_min_frames", "playback_speed", "enable_auto_upload",
                               "ignore_update", "review_show_boxes", "review_show_confidence",
                               "tutorial_completed", "detection_labels", "last_drone_type",
                               "processing_device")},
            {"playback_min_frames": "7", "playback_speed": "1.0", "enable_auto_upload": "true",
             "ignore_update": "true", "review_show_boxes": "0", "review_show_confidence": "1",
             "tutorial_completed": "true", "detection_labels": '["A", "B"]',
             "last_drone_type": "Air 2S", "processing_device": "cpu"})
        s.enable_auto_upload = False
        s.ignore_update = False
        self.assertEqual((v["enable_auto_upload"], v["ignore_update"]), ("false", "false"))

    def test_annotation_color_fallbacks(self):
        for stored, want in (("1,2,3", (1, 2, 3)), (" 4, 5 ,6", (4, 5, 6)), ("1,2", (255, 96, 31)),
                             ("a,b,c", (255, 96, 31)), ("", (255, 96, 31)), ("1,2,3,4", (255, 96, 31))):
            with self.subTest(stored=stored):
                self.assertEqual(AppSettings(DictStore(annotation_color=stored)).annotation_color, want)

    def test_wrap(self):
        s = AppSettings(DictStore())
        self.assertIs(AppSettings.wrap(s), s)
        store = DictStore()
        self.assertIs(AppSettings.wrap(store).store, store)

    def test_every_key_has_a_default_entry(self):
        keys = {v for k, v in vars(Key).items() if k.isupper()}
        self.assertEqual(keys, set(st.DEFAULTS))


class ResolutionKeyTest(unittest.TestCase):
    def test_same_as_eval_on_real_keys(self):
        keys = [k for d in DEFAULT_DRONE_SETTINGS.values() for k in d["Resolution"]]
        keys += [resolution_key(1920, 1080), "(3840, 2160)", "(1920,1080)", " (1, 2) "]
        for key in keys:
            with self.subTest(key=key):
                self.assertEqual(parse_resolution_key(key), eval(key.strip()))  # noqa: S307

    def test_rejects_non_resolutions(self):
        for bad in ("__import__('os').getcwd()", "(1, 2, 3)", "1920x1080", "", "(1,)",
                    "('a', 'b')", "(True, False)", "None"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_resolution_key(bad)


class LegacyIniTest(unittest.TestCase):
    """Old-format .ini files, through real QSettings (no QApplication needed)."""

    @classmethod
    def setUpClass(cls):
        ok, why = qt_isolation.qt_stack_available()
        if not ok:
            raise unittest.SkipTest(why)
        from PyQt6.QtCore import QSettings
        cls.QSettings = QSettings

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.path = str(Path(self._td.name) / "SharkEye_App.ini")

    def tearDown(self):
        self._td.cleanup()

    def _open(self):
        return self.QSettings(self.path, self.QSettings.Format.IniFormat)

    @staticmethod
    def _old_reads(qs):
        """Every read, written the way the pre-step-2 code wrote it."""
        import review_status as rs
        color_str = str(qs.value("annotation_color", "255,96,31") or "")
        try:
            color = tuple(int(c.strip()) for c in color_str.split(","))
            if len(color) != 3:
                color = (255, 96, 31)
        except ValueError:
            color = (255, 96, 31)
        return {
            "confidence_threshold": float(qs.value("confidence_threshold", "0.40")),
            "confidence_text": qs.value("confidence_threshold"),
            "min_frames_text": qs.value("min_frames"),
            "playback_min_frames": int(qs.value("playback_min_frames")),
            "playback_speed": float(qs.value("playback_speed", "0.5")),
            "enable_auto_upload": str(qs.value("enable_auto_upload", "false")).lower() == "true",
            "ignore_update": str(qs.value("ignore_update", "false")).lower() == "true",
            "drone_settings": json.loads(qs.value("drone_settings")),
            "annotation_color": color,
            "box_thickness": int(qs.value("box_thickness", "2")),
            "text_thickness": int(qs.value("text_thickness", "2")),
            "text_scale": float(qs.value("text_scale", "2.0")),
            "processing_device": str(qs.value("processing_device", "auto") or "auto"),
            "last_drone_type": qs.value("last_drone_type"),
            "last_flight_location": qs.value("last_flight_location"),
            "review_order": qs.value("review_order", rs.DEFAULT_REVIEW_ORDER),
            "review_show_boxes": qs.value("review_show_boxes", "1") == "1",
            "review_show_confidence": qs.value("review_show_confidence", "1") == "1",
            "tutorial_completed": str(qs.value("tutorial_completed", "false")).lower() == "true",
            "window_geometry": qs.value("window/geometry"),
            "detection_labels": json.loads(qs.value("detection_labels")),
        }

    @staticmethod
    def _new_reads(s):
        return {
            "confidence_threshold": s.confidence_threshold,
            "confidence_text": s.get(Key.CONFIDENCE_THRESHOLD),
            "min_frames_text": s.get(Key.MIN_FRAMES),
            "playback_min_frames": s.playback_min_frames,
            "playback_speed": s.playback_speed,
            "enable_auto_upload": s.enable_auto_upload,
            "ignore_update": s.ignore_update,
            "drone_settings": s.drone_settings,
            "annotation_color": s.annotation_color,
            "box_thickness": s.box_thickness,
            "text_thickness": s.text_thickness,
            "text_scale": s.text_scale,
            "processing_device": s.processing_device,
            "last_drone_type": s.last_drone_type,
            "last_flight_location": s.last_flight_location,
            "review_order": s.review_order,
            "review_show_boxes": s.review_show_boxes,
            "review_show_confidence": s.review_show_confidence,
            "tutorial_completed": s.tutorial_completed,
            "window_geometry": s.window_geometry,
            "detection_labels": s.detection_labels,
        }

    def _write_old(self):
        """A user's store as the old code wrote it (custom values everywhere)."""
        from PyQt6.QtCore import QByteArray
        qs = self._open()
        drones = dict(DEFAULT_DRONE_SETTINGS)
        drones["My Drone"] = {"Resolution": {"(3840, 2160)": 1.2}}
        qs.setValue("drone_settings", json.dumps(drones))
        qs.setValue("confidence_threshold", "0.55")
        qs.setValue("min_frames", "9")
        qs.setValue("playback_min_frames", "3")
        qs.setValue("playback_speed", "1.0")
        qs.setValue("enable_auto_upload", "true")
        qs.setValue("ignore_update", "true")
        qs.setValue("detection_labels", json.dumps(["Shark", "Seal"]))
        qs.setValue("annotation_color", "10,20,30")
        qs.setValue("box_thickness", "4")
        qs.setValue("text_thickness", "3")
        qs.setValue("text_scale", "1.5")
        qs.setValue("processing_device", "cpu")
        qs.setValue("last_drone_type", "My Drone")
        qs.setValue("last_flight_location", "Padaro, Beach")
        qs.setValue("review_order", "video")
        qs.setValue("review_show_boxes", "0")
        qs.setValue("review_show_confidence", "1")
        qs.setValue("tutorial_completed", "true")
        qs.setValue("window/geometry", QByteArray(b"\x01\x02geom"))
        qs.sync()

    def test_old_ini_reads_identically(self):
        self._write_old()
        old = self._old_reads(self._open())
        new = self._new_reads(AppSettings(self._open()))
        for key in old:
            with self.subTest(key=key):
                self.assertEqual(new[key], old[key])
        self.assertEqual(new["confidence_threshold"], 0.55)
        self.assertEqual(new["last_flight_location"], "Padaro, Beach")
        self.assertEqual(bytes(new["window_geometry"]), b"\x01\x02geom")

    def test_hand_written_ini(self):
        """A literal .ini as an older build left it on disk."""
        Path(self.path).write_text(
            "[General]\n"
            "confidence_threshold=0.40\n"
            "min_frames=5\n"
            "playback_min_frames=5\n"
            "playback_speed=0.5\n"
            "enable_auto_upload=false\n"
            "ignore_update=false\n"
            'drone_settings="{\\"Air 2S\\": {\\"Resolution\\": {\\"(2688, 1512)\\": 1.1082840750163994}}}"\n'
            'detection_labels="[\\"Shark\\", \\"Kelp\\"]"\n'
            "last_drone_type=Air 2S\n"
            "review_box_color=\"1,2,3\"\n")
        old = self._old_reads(self._open())
        new = self._new_reads(AppSettings(self._open()))
        self.assertEqual(new, old)
        self.assertEqual(new["drone_settings"]["Air 2S"]["Resolution"]["(2688, 1512)"],
                         math.radians(63.5))
        self.assertEqual(new["detection_labels"], ["Shark", "Kelp"])

    def test_new_writes_read_the_old_way(self):
        s = AppSettings(self._open())
        s.seed_defaults()
        s.set(Key.CONFIDENCE_THRESHOLD, "0.55")
        s.playback_min_frames = 3
        s.playback_speed = 1.0
        s.enable_auto_upload = True
        s.review_show_boxes = False
        s.last_flight_location = "Padaro, Beach"
        s.sync()
        old = self._old_reads(self._open())
        self.assertEqual(old["confidence_threshold"], 0.55)
        self.assertEqual(old["playback_min_frames"], 3)
        self.assertEqual(old["playback_speed"], 1.0)
        self.assertTrue(old["enable_auto_upload"])
        self.assertFalse(old["review_show_boxes"])
        self.assertEqual(old["last_flight_location"], "Padaro, Beach")
        self.assertEqual(old["drone_settings"], DEFAULT_DRONE_SETTINGS)
        self.assertEqual(old["detection_labels"], DEFAULT_DETECTION_LABELS)


if __name__ == "__main__":
    unittest.main()
