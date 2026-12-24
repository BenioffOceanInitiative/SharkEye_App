"""Characterisation tests for the pure helpers that used to live in src/sharkeye_app.py.

Audit Part B problem 6 listed ~20 helpers with no Qt in their logic in the GUI module:
format_*, validate_*, the experiment-note helpers, upload state,
experiment_fingerprint, upload_experiment, add_drone_to_settings,
label_to_yolo_class, and a few neighbours. These tests pinned their behaviour
(quirks included, marked "current behaviour") before refactor step 1 moved them to
src/sharkeye/ (formatting, domain/labels, domain/drones, storage/experiment,
services/upload); they now import those modules directly, with no Qt.

``ReExportTest`` still needs the GUI module (PyQt6 + torch +
ultralytics, behind tests/qt_isolation.py) and skip without it.
No network: upload_experiment's HTTP call is mocked.
"""
import csv
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import qt_isolation  # noqa: E402
from sharkeye import formatting as fmt  # noqa: E402
from sharkeye import settings  # noqa: E402
from sharkeye.domain import drones, labels  # noqa: E402
from sharkeye.storage import experiment  # noqa: E402
from sharkeye.services import upload  # noqa: E402

import logging  # noqa: E402
logging.getLogger("sharkeye").setLevel(logging.ERROR)  # the upload helpers log every step

_APP = {}


def _app():
    """The GUI module, imported once behind qt_isolation; skips the test without Qt."""
    if "app" not in _APP:
        ok, why = qt_isolation.qt_stack_available()
        if not ok:
            raise unittest.SkipTest(why)
        _APP["app"], _ = qt_isolation.import_app()
    return _APP["app"]


class FakeSettings:
    """The two QSettings methods the helpers use, over a dict."""

    def __init__(self, **values):
        self.values = dict(values)

    def value(self, key, default=None):
        return self.values.get(key, default)

    def setValue(self, key, value):
        self.values[key] = value


def _touch(path, data=b"x"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return path


class TmpDirTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()


# --------------------------------------------------------------------- formatting
class FormatTimeTest(unittest.TestCase):
    def test_under_a_minute(self):
        self.assertEqual(fmt.format_time(0), "0.00 seconds")
        self.assertEqual(fmt.format_time(59.5), "59.50 seconds")

    def test_one_minute(self):
        self.assertEqual(fmt.format_time(60), "1 minute 0 seconds")
        self.assertEqual(fmt.format_time(75.4), "1 minute 15 seconds")
        # current behaviour: rounds the seconds, so 119.6 s reads "1 minute 60 seconds"
        self.assertEqual(fmt.format_time(119.6), "1 minute 60 seconds")

    def test_minutes(self):
        self.assertEqual(fmt.format_time(125.9), "2 minutes 5 seconds")
        self.assertEqual(fmt.format_time(3600), "60 minutes 0 seconds")


class ExperimentDateTest(unittest.TestCase):
    def test_validate_experiment_date(self):
        self.assertTrue(experiment.validate_experiment_date("09252025_110653"))
        for bad in ("2025-09-25", "13252025_110653", "09252025_250000", "", "logs", "09252025"):
            with self.subTest(bad=bad):
                self.assertFalse(experiment.validate_experiment_date(bad))

    @unittest.skipIf(sys.platform == "win32", "uses the %-m (mac/linux) branch")
    def test_folder_to_human(self):
        f = experiment.format_experiment_date
        self.assertEqual(f("09252025_110653"), "2025/9/25 11:06:53 AM")
        self.assertEqual(f("12012024_230000"), "2024/12/1 11:00:00 PM")
        self.assertEqual(f("not_a_date"), "not_a_date")

    def test_human_to_folder(self):
        f = lambda s: experiment.format_experiment_date(s, to_human=False)  # noqa: E731
        self.assertEqual(f("2025/9/25 11:06:53 AM"), "09252025_110653")
        self.assertEqual(f("2025/09/25 11:06:53 PM"), "09252025_230653")
        self.assertEqual(f("2025/1/2 12:00:00 AM"), "01022025_000000")
        self.assertEqual(f("2025/1/2 12:30:00 PM"), "01022025_123000")
        self.assertEqual(f("garbage"), "garbage")

    @unittest.skipIf(sys.platform == "win32", "uses the %-m (mac/linux) branch")
    def test_round_trip(self):
        for folder in ("09252025_110653", "01022025_000000", "12312024_235959"):
            human = experiment.format_experiment_date(folder)
            self.assertEqual(experiment.format_experiment_date(human, to_human=False), folder)


class SmallHelpersTest(unittest.TestCase):
    def test_label_to_yolo_class(self):
        self.assertEqual(labels.label_to_yolo_class("Shark"), 0)
        self.assertEqual(labels.label_to_yolo_class("  shark "), 0)
        self.assertEqual(labels.label_to_yolo_class("KELP"), 1)
        for other in ("Dolphin", "Low confidence", "", None, "Sharks"):
            self.assertEqual(labels.label_to_yolo_class(other), 2)
        self.assertEqual(labels.YOLO_CLASS_NAMES, ["shark", "kelp", "other"])

    def test_csv_value_is_empty(self):
        import numpy as np
        for empty in (None, float("nan"), np.nan, "", "   "):
            self.assertTrue(fmt._csv_value_is_empty(empty), repr(empty))
        for value in (0, 0.0, "0", "x", 12.5):
            self.assertFalse(fmt._csv_value_is_empty(value), repr(value))

    def test_strip_status_emoji(self):
        self.assertEqual(fmt._strip_status_emoji("🔎 a.mp4"), "a.mp4")
        self.assertEqual(fmt._strip_status_emoji("✅ a.mp4"), "a.mp4")
        self.assertEqual(fmt._strip_status_emoji("❌ a.mp4"), "a.mp4")
        self.assertEqual(fmt._strip_status_emoji("a.mp4"), "a.mp4")

    def test_default_experiment_note(self):
        self.assertEqual(experiment.default_experiment_note(["a.mp4", "b.mp4"]), "a.mp4, b.mp4")
        self.assertEqual(experiment.default_experiment_note([]), "")


# --------------------------------------------------------------------- settings
class SettingsHelpersTest(unittest.TestCase):
    def test_ensure_app_settings_seeds_defaults(self):
        s = settings.ensure_app_settings(FakeSettings())
        v = s.values
        self.assertEqual(json.loads(v["drone_settings"]), drones.DEFAULT_DRONE_SETTINGS)
        self.assertEqual(v["confidence_threshold"], "0.40")
        self.assertEqual(v["min_frames"], "5")
        self.assertEqual(v["playback_min_frames"], "5")
        self.assertEqual(v["playback_speed"], "0.5")
        self.assertEqual(v["enable_auto_upload"], "false")
        self.assertEqual(v["ignore_update"], "false")
        self.assertEqual(json.loads(v["detection_labels"]), labels.DEFAULT_DETECTION_LABELS)

    def test_ensure_app_settings_keeps_existing(self):
        s = FakeSettings(confidence_threshold="0.7", min_frames="9")
        settings.ensure_app_settings(s)
        self.assertEqual(s.values["confidence_threshold"], "0.7")
        self.assertEqual(s.values["min_frames"], "9")

    def test_get_drone_settings_dict(self):
        self.assertEqual(settings.get_drone_settings_dict(FakeSettings()), drones.DEFAULT_DRONE_SETTINGS)
        custom = {"X": {"Resolution": {"(1, 2)": 0.5}}}
        self.assertEqual(settings.get_drone_settings_dict(FakeSettings(drone_settings=json.dumps(custom))),
                         custom)

    def test_detection_labels_round_trip_and_fallbacks(self):
        s = FakeSettings()
        self.assertEqual(settings.get_detection_labels(s), labels.DEFAULT_DETECTION_LABELS)
        settings.save_detection_labels(s, ["A", "B"])
        self.assertEqual(settings.get_detection_labels(s), ["A", "B"])
        for bad in ("not json", "[]", '{"a": 1}', "[1, 2]"):
            with self.subTest(bad=bad):
                self.assertEqual(settings.get_detection_labels(FakeSettings(detection_labels=bad)),
                                 labels.DEFAULT_DETECTION_LABELS)
        # The returned default is a copy, not the module constant.
        got = settings.get_detection_labels(FakeSettings())
        got.append("Z")
        self.assertNotIn("Z", labels.DEFAULT_DETECTION_LABELS)



class DroneHelpersTest(unittest.TestCase):
    def test_add_drone_to_settings(self):
        s = FakeSettings()
        self.assertIsNone(drones.add_drone_to_settings(s, " My Drone ", "1920", " 1080 ", "1.2"))
        self.assertEqual(json.loads(s.values["drone_settings"]),
                         {"My Drone": {"Resolution": {"(1920, 1080)": 1.2}}})
        # A second resolution is merged into the same drone; existing drones are kept.
        self.assertIsNone(drones.add_drone_to_settings(s, "My Drone", "3840", "2160", "0.9"))
        self.assertEqual(json.loads(s.values["drone_settings"])["My Drone"]["Resolution"],
                         {"(1920, 1080)": 1.2, "(3840, 2160)": 0.9})

    def test_add_drone_to_settings_rejects(self):
        cases = {
            ("", "1", "1", "1"): "All fields must be filled.",
            ("D", "1", "", "1"): "All fields must be filled.",
            ("D", "1.5", "1", "1"): "Width and Height must be positive integers.",
            ("D", "-1", "1", "1"): "Width and Height must be positive integers.",
            ("D", "1", "1", "0"): "FOV must be a positive number (in radians).",
            ("D", "1", "1", "abc"): "FOV must be a positive number (in radians).",
        }
        for args, msg in cases.items():
            s = FakeSettings()
            with self.subTest(args=args):
                self.assertEqual(drones.add_drone_to_settings(s, *args), msg)
                self.assertNotIn("drone_settings", s.values)

    def test_add_drone_to_settings_corrupt_json_starts_fresh(self):
        s = FakeSettings(drone_settings="{broken")
        self.assertIsNone(drones.add_drone_to_settings(s, "D", "1", "2", "3"))
        self.assertEqual(json.loads(s.values["drone_settings"]), {"D": {"Resolution": {"(1, 2)": 3.0}}})


# --------------------------------------------------------------------- experiment folders
class ExperimentFolderTest(TmpDirTest):
    def test_validate_experiment_folder(self):
        exp = self.tmp / "exp"
        self.assertFalse(experiment.validate_experiment_folder(exp))
        (exp / "detection_results").mkdir(parents=True)
        self.assertFalse(experiment.validate_experiment_folder(exp))
        _touch(exp / "detection_results" / "a.mp4.csv")
        self.assertTrue(experiment.validate_experiment_folder(str(exp)))

    def test_video_names_from_clips(self):
        exp = self.tmp
        for n in ("clip.mp4_1.mp4", "clip.mp4_2.mp4", "TRIM_2023-05-05_DJI_0516.MP4_3.gif",
                  "noid.gif", "ignore.txt"):
            _touch(exp / "tracking_gifs" / n)
        _touch(exp / "detection_results" / "fromcsv.mp4.csv")
        self.assertEqual(experiment.get_experiment_video_names(exp),
                         ["TRIM_2023-05-05_DJI_0516.MP4", "clip.mp4", "noid"])  # no "_<id>": stem

    def test_video_names_fall_back_to_csvs(self):
        exp = self.tmp
        _touch(exp / "detection_results" / "b.mp4.csv")
        _touch(exp / "detection_results" / "a.MP4.csv")
        _touch(exp / "detection_results" / "notes.txt")
        self.assertEqual(experiment.get_experiment_video_names(exp), ["a.MP4", "b.mp4"])
        self.assertEqual(experiment.get_experiment_video_names(self.tmp / "missing"), [])

    def test_add_experiment_info(self):
        # current behaviour: the no-clips text says "sharks", the normal one "detections"
        self.assertEqual(experiment.add_experiment_info(self.tmp), "(0 video, 0 sharks)")
        _touch(self.tmp / "tracking_gifs" / "a.mp4_1.mp4")
        self.assertEqual(experiment.add_experiment_info(self.tmp), "(1 video, 1 detection)")
        _touch(self.tmp / "tracking_gifs" / "a.mp4_2.mp4")
        _touch(self.tmp / "tracking_gifs" / "b.mp4_1.gif")
        self.assertEqual(experiment.add_experiment_info(self.tmp), "(2 videos, 3 detections)")

    def test_notes(self):
        exp = self.tmp
        self.assertEqual(experiment.get_experiment_note_path(exp), exp / "experiment_note.txt")
        self.assertEqual(experiment.read_experiment_note(exp), "")
        _touch(exp / "detection_results" / "v1.mp4.csv")
        self.assertEqual(experiment.read_experiment_note(exp), "v1.mp4")  # default: the video names
        experiment.write_experiment_note(exp, "  windy day \n")
        self.assertEqual((exp / "experiment_note.txt").read_text(), "windy day")
        self.assertEqual(experiment.read_experiment_note(exp), "windy day")
        experiment.write_experiment_note(exp, "   ")  # blank clears an existing note file
        self.assertEqual((exp / "experiment_note.txt").read_text(), "")
        self.assertEqual(experiment.read_experiment_note(exp), "")
        other = self.tmp / "other"
        other.mkdir()
        experiment.write_experiment_note(other, "")  # blank with no file: no file is created
        self.assertFalse((other / "experiment_note.txt").exists())

    @unittest.skipIf(sys.platform == "win32", "uses the %-m (mac/linux) branch")
    def test_build_experiment_display_name(self):
        exp = self.tmp / "09252025_110653"
        _touch(exp / "tracking_gifs" / "v.mp4_1.mp4")
        self.assertEqual(experiment.build_experiment_display_name(exp.name, exp),
                         "2025/9/25 11:06:53 AM (1 video, 1 detection) — v.mp4")
        experiment.write_experiment_note(exp, "note")
        self.assertEqual(experiment.build_experiment_display_name(exp.name, exp),
                         "2025/9/25 11:06:53 AM (1 video, 1 detection) — note")

    def test_remove_partial_video_outputs(self):
        out = self.tmp
        doomed = [out / "frames" / "v.mp4_1.jpg", out / "masks" / "v.mp4_12.jpg",
                  out / "bounding_boxes" / "v_3.jpg", out / "tracking_gifs" / "v.mp4_1.mp4",
                  out / "shark_frames" / "v.mp4_1" / "frame_0000.jpg"]
        kept = [out / "frames" / "v2.mp4_1.jpg", out / "frames" / "other.mp4_1.jpg",
                out / "frames" / "v.mp4_x.jpg", out / "detection_results" / "v.mp4.csv",
                out / "shark_frames" / "classes.txt"]
        for p in doomed + kept:
            _touch(p)
        experiment._remove_partial_video_outputs(str(out), "v.mp4")
        for p in doomed:
            self.assertFalse(p.exists(), p)
        self.assertFalse((out / "shark_frames" / "v.mp4_1").exists())
        for p in kept:
            self.assertTrue(p.exists(), p)


# --------------------------------------------------------------------- upload
def _make_experiment(root):
    exp = Path(root) / "09252025_110653"
    _touch(exp / "detection_results" / "v.mp4.csv", "video_name,Label\nv.mp4,Shark\n")
    _touch(exp / "shark_frames" / "v.mp4_1" / "frame_0000.txt", "0 0.5 0.5 0.1 0.1\n")
    _touch(exp / "experiment_note.txt", "not uploaded")
    return exp


class UploadStateTest(TmpDirTest):
    def test_read_missing_or_bad(self):
        self.assertEqual(upload.read_upload_state(self.tmp), {})
        _touch(self.tmp / "upload_state.json", "not json")
        self.assertEqual(upload.read_upload_state(self.tmp), {})
        _touch(self.tmp / "upload_state.json", "[1, 2]")
        self.assertEqual(upload.read_upload_state(self.tmp), {})

    def test_write_merges(self):
        self.assertEqual(upload.write_upload_state(self.tmp, status="uploading", attempts=1),
                         {"status": "uploading", "attempts": 1})
        state = upload.write_upload_state(self.tmp, status="failed")
        self.assertEqual(state, {"status": "failed", "attempts": 1})
        self.assertEqual(upload.read_upload_state(self.tmp), state)
        self.assertFalse((self.tmp / "upload_state.json.tmp").exists())

    def test_pending_upload_experiments(self):
        for name, status in (("a", "uploading"), ("b", "failed"), ("c", "uploaded")):
            (self.tmp / name).mkdir()
            upload.write_upload_state(self.tmp / name, status=status)
        (self.tmp / "d").mkdir()
        with mock.patch.object(upload, "get_results_dir", lambda: str(self.tmp)):
            self.assertEqual(upload.pending_upload_experiments(),
                             [str(self.tmp / "a"), str(self.tmp / "b")])
        with mock.patch.object(upload, "get_results_dir", lambda: str(self.tmp / "missing")):
            self.assertEqual(upload.pending_upload_experiments(), [])

    def test_experiment_fingerprint(self):
        exp = _make_experiment(self.tmp)
        fp = upload.experiment_fingerprint(exp)
        self.assertRegex(fp, r"^[0-9a-f]{64}$")
        self.assertEqual(upload.experiment_fingerprint(str(exp)), fp)
        # Files outside the upload folders (note, upload_state.json) do not count.
        _touch(exp / "experiment_note.txt", "changed")
        upload.write_upload_state(exp, status="uploaded")
        self.assertEqual(upload.experiment_fingerprint(exp), fp)
        _touch(exp / "detection_results" / "v.mp4.csv", "video_name,Label\nv.mp4,Kelp\n")
        fp2 = upload.experiment_fingerprint(exp)
        self.assertNotEqual(fp2, fp)
        # A rename changes it too (the relative path is hashed).
        os.rename(exp / "detection_results" / "v.mp4.csv", exp / "detection_results" / "w.mp4.csv")
        self.assertNotEqual(upload.experiment_fingerprint(exp), fp2)


class UploadZipTest(TmpDirTest):
    def test_add_experiment_to_zip(self):
        import cv2
        import numpy as np
        exp = _make_experiment(self.tmp)
        (exp / "frames").mkdir()
        cv2.imwrite(str(exp / "frames" / "v.mp4_1.jpg"), np.zeros((2160, 3840, 3), np.uint8))
        cv2.imwrite(str(exp / "frames" / "small.png"), np.zeros((100, 200, 3), np.uint8))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            n = upload.add_experiment_to_zip(z, str(exp))
        with zipfile.ZipFile(buf) as z:
            names = sorted(z.namelist())
            big = cv2.imdecode(np.frombuffer(z.read("frames/v.mp4_1.jpg"), np.uint8), cv2.IMREAD_COLOR)
            csv_bytes = z.read("detection_results/v.mp4.csv")
        self.assertEqual(n, 4)
        self.assertEqual(names, ["detection_results/v.mp4.csv", "frames/small.png",
                                 "frames/v.mp4_1.jpg", "shark_frames/v.mp4_1/frame_0000.txt"])
        self.assertEqual(big.shape[:2], (1080, 1920))  # downscaled to fit 1920x1080
        self.assertEqual(csv_bytes, (exp / "detection_results" / "v.mp4.csv").read_bytes())

    def test_downscale_image_bytes(self):
        import cv2
        import numpy as np
        p = self.tmp / "a.jpg"
        cv2.imwrite(str(p), np.zeros((1000, 4000, 3), np.uint8))
        img = cv2.imdecode(np.frombuffer(upload._downscale_image_bytes(str(p)), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(img.shape[:2], (480, 1920))
        self.assertIsNone(upload._downscale_image_bytes(str(self.tmp / "missing.jpg")))
        _touch(self.tmp / "bad.jpg", "not an image")
        self.assertIsNone(upload._downscale_image_bytes(str(self.tmp / "bad.jpg")))


class UploadExperimentTest(TmpDirTest):
    URL = "https://example.invalid/upload"

    def _resp(self, code):
        return mock.Mock(status_code=code)

    def _run(self, codes, **kw):
        exp = _make_experiment(self.tmp)
        sleeps, statuses = [], []
        side = [c if isinstance(c, Exception) else self._resp(c) for c in codes]
        with mock.patch.object(upload.requests, "post", side_effect=side) as post:
            result = upload.upload_experiment(self.URL, exp, status_cb=statuses.append,
                                           sleep=sleeps.append, **kw)
        return exp, result, post, sleeps, statuses

    def test_success_first_try(self):
        exp, (ok, msg), post, sleeps, statuses = self._run([200])
        self.assertEqual((ok, msg), (True, "Folder uploaded successfully"))
        self.assertEqual(post.call_count, 1)
        args, kwargs = post.call_args
        self.assertEqual(args, (self.URL,))
        self.assertEqual(kwargs["timeout"], upload.UPLOAD_TIMEOUT_S)
        self.assertEqual(kwargs["files"]["file"][0], "09252025_110653.zip")
        self.assertEqual(sleeps, [])
        state = upload.read_upload_state(exp)
        self.assertEqual(state["status"], "uploaded")
        self.assertEqual(state["attempts"], 1)
        self.assertEqual(state["fingerprint"], upload.experiment_fingerprint(exp))
        self.assertTrue(statuses[0].startswith("Preparing 09252025_110653"))

    def test_retries_5xx_and_timeouts_with_backoff(self):
        exp, (ok, _), post, sleeps, _ = self._run(
            [500, upload.requests.Timeout("slow"), 429, 200])
        self.assertTrue(ok)
        self.assertEqual(post.call_count, 4)
        self.assertEqual(len(sleeps), 3)
        for got, base in zip(sleeps, (2.0, 4.0, 8.0)):
            self.assertGreaterEqual(got, base)
            self.assertLess(got, base + 1.0)
        self.assertEqual(upload.read_upload_state(exp)["attempts"], 4)

    def test_gives_up_after_max_attempts(self):
        exp, (ok, msg), post, sleeps, _ = self._run([503] * upload.UPLOAD_MAX_ATTEMPTS)
        self.assertFalse(ok)
        self.assertEqual(msg, f"Upload failed after {upload.UPLOAD_MAX_ATTEMPTS} attempt(s): HTTP 503")
        self.assertEqual(post.call_count, upload.UPLOAD_MAX_ATTEMPTS)
        state = upload.read_upload_state(exp)
        self.assertEqual((state["status"], state["last_error"]), ("failed", "HTTP 503"))

    def test_4xx_fails_at_once(self):
        exp, (ok, msg), post, sleeps, _ = self._run([413])
        self.assertFalse(ok)
        self.assertIn("HTTP 413 (experiment is larger than the upload endpoint accepts)", msg)
        self.assertEqual((post.call_count, sleeps), (1, []))

    def test_skip_if_unchanged(self):
        exp, (ok, _), _, _, _ = self._run([200])
        with mock.patch.object(upload.requests, "post") as post:
            ok, msg = upload.upload_experiment(self.URL, exp, skip_if_unchanged=True, sleep=lambda s: None)
        self.assertEqual((ok, msg), (True, "Already uploaded (no changes since the last upload)"))
        post.assert_not_called()
        # A change since the last upload sends it again.
        _touch(exp / "detection_results" / "v.mp4.csv", "video_name,Label\nv.mp4,Kelp\n")
        with mock.patch.object(upload.requests, "post", return_value=self._resp(200)) as post:
            ok, _ = upload.upload_experiment(self.URL, exp, skip_if_unchanged=True, sleep=lambda s: None)
        self.assertTrue(ok)
        post.assert_called_once()

    def test_relabels_yolo_before_zipping(self):
        exp = _make_experiment(self.tmp)
        _touch(exp / "detection_results" / "v.mp4.csv", "video_name,Track Id,Label\nv.mp4,1,Kelp\n")
        with mock.patch.object(upload.requests, "post", return_value=self._resp(200)):
            ok, _ = upload.upload_experiment(self.URL, exp, sleep=lambda s: None)
        self.assertTrue(ok)
        self.assertEqual((exp / "shark_frames" / "v.mp4_1" / "frame_0000.txt").read_text(),
                         "1 0.5 0.5 0.1 0.1\n")

    def test_no_temp_zip_left_behind(self):
        before = set(os.listdir(tempfile.gettempdir()))
        self._run([200])
        leftover = {n for n in set(os.listdir(tempfile.gettempdir())) - before
                    if n.startswith("sharkeye_09252025_110653_")}
        self.assertEqual(leftover, set())


class ReExportTest(unittest.TestCase):
    """sharkeye_app still exposes every moved helper, as the very same object."""

    MOVED = {
        fmt: ["format_time", "_csv_value_is_empty", "_strip_status_emoji"],
        labels: ["DEFAULT_DETECTION_LABELS", "YOLO_CLASS_NAMES", "label_to_yolo_class"],
        drones: ["add_drone_to_settings", "DEFAULT_DRONE_SETTINGS"],
        experiment: ["validate_experiment_folder", "validate_experiment_date",
                     "format_experiment_date", "get_experiment_video_names", "add_experiment_info",
                     "EXPERIMENT_NOTE_FILENAME", "get_experiment_note_path",
                     "default_experiment_note", "read_experiment_note", "write_experiment_note",
                     "build_experiment_display_name", "_remove_partial_video_outputs"],
        settings: ["ensure_app_settings", "get_drone_settings_dict", "get_detection_labels",
                   "save_detection_labels"],
        upload: ["UPLOAD_FOLDERS", "UPLOAD_IMAGE_MAX_W", "UPLOAD_IMAGE_MAX_H", "UPLOAD_API_URL",
                 "UPLOAD_STATE_FILE", "UPLOAD_TIMEOUT_S", "UPLOAD_MAX_ATTEMPTS",
                 "UPLOAD_BACKOFF_BASE_S", "_downscale_image_bytes", "refresh_yolo_labels_from_csv",
                 "add_experiment_to_zip", "_utc_now_iso", "read_upload_state",
                 "write_upload_state", "experiment_fingerprint", "pending_upload_experiments",
                 "upload_experiment"],
    }

    def test_moved_names_are_reexported(self):
        app = _app()
        for mod, names in self.MOVED.items():
            for name in names:
                with self.subTest(module=mod.__name__, name=name):
                    self.assertIs(getattr(app, name), getattr(mod, name))

    def test_step4_5_names_are_reexported(self):
        """ExperimentStore (step 4) and the UI classes split into sharkeye.ui (step 5)."""
        app = _app()
        import importlib
        moved = {
            "sharkeye.storage.experiment": ["ExperimentStore", "detection_results_dir"],
            "sharkeye.ui.widgets": ["SwitchControl", "TrackingComboBox"],
            "sharkeye.ui.frame_player": ["FramePlayer"],
            "sharkeye.ui.upload": ["UploadJob", "start_background_upload", "_ACTIVE_UPLOAD_JOBS"],
            "sharkeye.ui.settings.common": ["settings_action_row"],
            "sharkeye.ui.settings.dialog": ["SettingsDialog"],
            "sharkeye.ui.settings.drones": ["DroneSettingsPage", "EditDroneDialog",
                                            "NewDroneDialog"],
            "sharkeye.ui.settings.experiments": ["HistoricalExperimentsPage", "CloudUploadPage"],
            "sharkeye.ui.settings.pages": ["ConfidencePage", "PlaybackSettingsPage",
                                           "ProcessingDevicePage", "DetectionLabelsPage",
                                           "AccessibilityPage", "render_annotation_preview"],
        }
        for mod_name, names in moved.items():
            mod = importlib.import_module(mod_name)
            for name in names:
                with self.subTest(module=mod_name, name=name):
                    self.assertIs(getattr(app, name), getattr(mod, name))
        # The QComboBox shadow is gone: sharkeye_app.QComboBox is PyQt's own class again.
        from PyQt6.QtWidgets import QComboBox
        self.assertIs(app.QComboBox, QComboBox)
        self.assertTrue(issubclass(app.TrackingComboBox, QComboBox))

    def test_write_detections_csv_wrapper_keeps_signature(self):
        import inspect
        app = _app()
        params = inspect.signature(app.write_detections_csv).parameters
        self.assertEqual(list(params), ["tracks", "output_dir", "tracker", "video_path",
                                        "flight_location", "drone_type", "altitude"])


if __name__ == "__main__":
    unittest.main()
