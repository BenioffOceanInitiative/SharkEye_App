"""Characterisation tests for the pure helpers that live in src/sharkeye_app.py.

Audit Part B problem 6 lists ~20 helpers with no Qt in their logic that sit in the
GUI module: format_*, validate_*, the experiment-note helpers, upload state,
experiment_fingerprint, upload_experiment, add_drone_to_settings,
label_to_yolo_class, and a few neighbours. These tests pin TODAY's behaviour
(quirks included, marked "current behaviour") so refactor step 1 can move them out
of the GUI file and prove nothing changed.

They import sharkeye_app for real (behind tests/qt_isolation.py: temp settings and
results), so they need PyQt6 + torch + ultralytics and are skipped without them.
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

import qt_isolation  # noqa: E402

app = None


def setUpModule():
    global app
    ok, why = qt_isolation.qt_stack_available()
    if not ok:
        raise unittest.SkipTest(why)
    app, _tmp = qt_isolation.import_app()
    import logging
    logging.getLogger("sharkeye").setLevel(logging.ERROR)  # the upload helpers log every step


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
        self.assertEqual(app.format_time(0), "0.00 seconds")
        self.assertEqual(app.format_time(59.5), "59.50 seconds")

    def test_one_minute(self):
        self.assertEqual(app.format_time(60), "1 minute 0 seconds")
        self.assertEqual(app.format_time(75.4), "1 minute 15 seconds")
        # current behaviour: rounds the seconds, so 119.6 s reads "1 minute 60 seconds"
        self.assertEqual(app.format_time(119.6), "1 minute 60 seconds")

    def test_minutes(self):
        self.assertEqual(app.format_time(125.9), "2 minutes 5 seconds")
        self.assertEqual(app.format_time(3600), "60 minutes 0 seconds")


class ExperimentDateTest(unittest.TestCase):
    def test_validate_experiment_date(self):
        self.assertTrue(app.validate_experiment_date("09252025_110653"))
        for bad in ("2025-09-25", "13252025_110653", "09252025_250000", "", "logs", "09252025"):
            with self.subTest(bad=bad):
                self.assertFalse(app.validate_experiment_date(bad))

    @unittest.skipIf(sys.platform == "win32", "uses the %-m (mac/linux) branch")
    def test_folder_to_human(self):
        f = app.format_experiment_date
        self.assertEqual(f("09252025_110653"), "2025/9/25 11:06:53 AM")
        self.assertEqual(f("12012024_230000"), "2024/12/1 11:00:00 PM")
        self.assertEqual(f("not_a_date"), "not_a_date")

    def test_human_to_folder(self):
        f = lambda s: app.format_experiment_date(s, to_human=False)  # noqa: E731
        self.assertEqual(f("2025/9/25 11:06:53 AM"), "09252025_110653")
        self.assertEqual(f("2025/09/25 11:06:53 PM"), "09252025_230653")
        self.assertEqual(f("2025/1/2 12:00:00 AM"), "01022025_000000")
        self.assertEqual(f("2025/1/2 12:30:00 PM"), "01022025_123000")
        self.assertEqual(f("garbage"), "garbage")

    @unittest.skipIf(sys.platform == "win32", "uses the %-m (mac/linux) branch")
    def test_round_trip(self):
        for folder in ("09252025_110653", "01022025_000000", "12312024_235959"):
            human = app.format_experiment_date(folder)
            self.assertEqual(app.format_experiment_date(human, to_human=False), folder)


class SmallHelpersTest(unittest.TestCase):
    def test_label_to_yolo_class(self):
        self.assertEqual(app.label_to_yolo_class("Shark"), 0)
        self.assertEqual(app.label_to_yolo_class("  shark "), 0)
        self.assertEqual(app.label_to_yolo_class("KELP"), 1)
        for other in ("Dolphin", "Low confidence", "", None, "Sharks"):
            self.assertEqual(app.label_to_yolo_class(other), 2)
        self.assertEqual(app.YOLO_CLASS_NAMES, ["shark", "kelp", "other"])

    def test_csv_value_is_empty(self):
        import numpy as np
        for empty in (None, float("nan"), np.nan, "", "   "):
            self.assertTrue(app._csv_value_is_empty(empty), repr(empty))
        for value in (0, 0.0, "0", "x", 12.5):
            self.assertFalse(app._csv_value_is_empty(value), repr(value))

    def test_strip_status_emoji(self):
        self.assertEqual(app._strip_status_emoji("🔎 a.mp4"), "a.mp4")
        self.assertEqual(app._strip_status_emoji("✅ a.mp4"), "a.mp4")
        self.assertEqual(app._strip_status_emoji("❌ a.mp4"), "a.mp4")
        self.assertEqual(app._strip_status_emoji("a.mp4"), "a.mp4")

    def test_default_experiment_note(self):
        self.assertEqual(app.default_experiment_note(["a.mp4", "b.mp4"]), "a.mp4, b.mp4")
        self.assertEqual(app.default_experiment_note([]), "")


# --------------------------------------------------------------------- settings
class SettingsHelpersTest(unittest.TestCase):
    def test_ensure_app_settings_seeds_defaults(self):
        s = app.ensure_app_settings(FakeSettings())
        v = s.values
        self.assertEqual(json.loads(v["drone_settings"]), app.DEFAULT_DRONE_SETTINGS)
        self.assertEqual(v["confidence_threshold"], "0.40")
        self.assertEqual(v["min_frames"], "5")
        self.assertEqual(v["playback_min_frames"], "5")
        self.assertEqual(v["playback_speed"], "0.5")
        self.assertEqual(v["enable_auto_upload"], "false")
        self.assertEqual(v["ignore_update"], "false")
        self.assertEqual(json.loads(v["detection_labels"]), app.DEFAULT_DETECTION_LABELS)

    def test_ensure_app_settings_keeps_existing(self):
        s = FakeSettings(confidence_threshold="0.7", min_frames="9")
        app.ensure_app_settings(s)
        self.assertEqual(s.values["confidence_threshold"], "0.7")
        self.assertEqual(s.values["min_frames"], "9")

    def test_get_drone_settings_dict(self):
        self.assertEqual(app.get_drone_settings_dict(FakeSettings()), app.DEFAULT_DRONE_SETTINGS)
        custom = {"X": {"Resolution": {"(1, 2)": 0.5}}}
        self.assertEqual(app.get_drone_settings_dict(FakeSettings(drone_settings=json.dumps(custom))),
                         custom)

    def test_detection_labels_round_trip_and_fallbacks(self):
        s = FakeSettings()
        self.assertEqual(app.get_detection_labels(s), app.DEFAULT_DETECTION_LABELS)
        app.save_detection_labels(s, ["A", "B"])
        self.assertEqual(app.get_detection_labels(s), ["A", "B"])
        for bad in ("not json", "[]", '{"a": 1}', "[1, 2]"):
            with self.subTest(bad=bad):
                self.assertEqual(app.get_detection_labels(FakeSettings(detection_labels=bad)),
                                 app.DEFAULT_DETECTION_LABELS)
        # The returned default is a copy, not the module constant.
        got = app.get_detection_labels(FakeSettings())
        got.append("Z")
        self.assertNotIn("Z", app.DEFAULT_DETECTION_LABELS)

    def test_add_drone_to_settings(self):
        s = FakeSettings()
        self.assertIsNone(app.add_drone_to_settings(s, " My Drone ", "1920", " 1080 ", "1.2"))
        self.assertEqual(json.loads(s.values["drone_settings"]),
                         {"My Drone": {"Resolution": {"(1920, 1080)": 1.2}}})
        # A second resolution is merged into the same drone; existing drones are kept.
        self.assertIsNone(app.add_drone_to_settings(s, "My Drone", "3840", "2160", "0.9"))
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
                self.assertEqual(app.add_drone_to_settings(s, *args), msg)
                self.assertNotIn("drone_settings", s.values)

    def test_add_drone_to_settings_corrupt_json_starts_fresh(self):
        s = FakeSettings(drone_settings="{broken")
        self.assertIsNone(app.add_drone_to_settings(s, "D", "1", "2", "3"))
        self.assertEqual(json.loads(s.values["drone_settings"]), {"D": {"Resolution": {"(1, 2)": 3.0}}})


# --------------------------------------------------------------------- experiment folders
class ExperimentFolderTest(TmpDirTest):
    def test_validate_experiment_folder(self):
        exp = self.tmp / "exp"
        self.assertFalse(app.validate_experiment_folder(exp))
        (exp / "detection_results").mkdir(parents=True)
        self.assertFalse(app.validate_experiment_folder(exp))
        _touch(exp / "detection_results" / "a.mp4.csv")
        self.assertTrue(app.validate_experiment_folder(str(exp)))

    def test_video_names_from_clips(self):
        exp = self.tmp
        for n in ("clip.mp4_1.mp4", "clip.mp4_2.mp4", "TRIM_2023-05-05_DJI_0516.MP4_3.gif",
                  "noid.gif", "ignore.txt"):
            _touch(exp / "tracking_gifs" / n)
        _touch(exp / "detection_results" / "fromcsv.mp4.csv")
        self.assertEqual(app.get_experiment_video_names(exp),
                         ["TRIM_2023-05-05_DJI_0516.MP4", "clip.mp4", "noid"])  # no "_<id>": stem

    def test_video_names_fall_back_to_csvs(self):
        exp = self.tmp
        _touch(exp / "detection_results" / "b.mp4.csv")
        _touch(exp / "detection_results" / "a.MP4.csv")
        _touch(exp / "detection_results" / "notes.txt")
        self.assertEqual(app.get_experiment_video_names(exp), ["a.MP4", "b.mp4"])
        self.assertEqual(app.get_experiment_video_names(self.tmp / "missing"), [])

    def test_add_experiment_info(self):
        # current behaviour: the no-clips text says "sharks", the normal one "detections"
        self.assertEqual(app.add_experiment_info(self.tmp), "(0 video, 0 sharks)")
        _touch(self.tmp / "tracking_gifs" / "a.mp4_1.mp4")
        self.assertEqual(app.add_experiment_info(self.tmp), "(1 video, 1 detection)")
        _touch(self.tmp / "tracking_gifs" / "a.mp4_2.mp4")
        _touch(self.tmp / "tracking_gifs" / "b.mp4_1.gif")
        self.assertEqual(app.add_experiment_info(self.tmp), "(2 videos, 3 detections)")

    def test_notes(self):
        exp = self.tmp
        self.assertEqual(app.get_experiment_note_path(exp), exp / "experiment_note.txt")
        self.assertEqual(app.read_experiment_note(exp), "")
        _touch(exp / "detection_results" / "v1.mp4.csv")
        self.assertEqual(app.read_experiment_note(exp), "v1.mp4")  # default: the video names
        app.write_experiment_note(exp, "  windy day \n")
        self.assertEqual((exp / "experiment_note.txt").read_text(), "windy day")
        self.assertEqual(app.read_experiment_note(exp), "windy day")
        app.write_experiment_note(exp, "   ")  # blank clears an existing note file
        self.assertEqual((exp / "experiment_note.txt").read_text(), "")
        self.assertEqual(app.read_experiment_note(exp), "")
        other = self.tmp / "other"
        other.mkdir()
        app.write_experiment_note(other, "")  # blank with no file: no file is created
        self.assertFalse((other / "experiment_note.txt").exists())

    @unittest.skipIf(sys.platform == "win32", "uses the %-m (mac/linux) branch")
    def test_build_experiment_display_name(self):
        exp = self.tmp / "09252025_110653"
        _touch(exp / "tracking_gifs" / "v.mp4_1.mp4")
        self.assertEqual(app.build_experiment_display_name(exp.name, exp),
                         "2025/9/25 11:06:53 AM (1 video, 1 detection) — v.mp4")
        app.write_experiment_note(exp, "note")
        self.assertEqual(app.build_experiment_display_name(exp.name, exp),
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
        app._remove_partial_video_outputs(str(out), "v.mp4")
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
        self.assertEqual(app.read_upload_state(self.tmp), {})
        _touch(self.tmp / "upload_state.json", "not json")
        self.assertEqual(app.read_upload_state(self.tmp), {})
        _touch(self.tmp / "upload_state.json", "[1, 2]")
        self.assertEqual(app.read_upload_state(self.tmp), {})

    def test_write_merges(self):
        self.assertEqual(app.write_upload_state(self.tmp, status="uploading", attempts=1),
                         {"status": "uploading", "attempts": 1})
        state = app.write_upload_state(self.tmp, status="failed")
        self.assertEqual(state, {"status": "failed", "attempts": 1})
        self.assertEqual(app.read_upload_state(self.tmp), state)
        self.assertFalse((self.tmp / "upload_state.json.tmp").exists())

    def test_pending_upload_experiments(self):
        for name, status in (("a", "uploading"), ("b", "failed"), ("c", "uploaded")):
            (self.tmp / name).mkdir()
            app.write_upload_state(self.tmp / name, status=status)
        (self.tmp / "d").mkdir()
        with mock.patch.object(app, "get_results_dir", lambda: str(self.tmp)):
            self.assertEqual(app.pending_upload_experiments(),
                             [str(self.tmp / "a"), str(self.tmp / "b")])
        with mock.patch.object(app, "get_results_dir", lambda: str(self.tmp / "missing")):
            self.assertEqual(app.pending_upload_experiments(), [])

    def test_experiment_fingerprint(self):
        exp = _make_experiment(self.tmp)
        fp = app.experiment_fingerprint(exp)
        self.assertRegex(fp, r"^[0-9a-f]{64}$")
        self.assertEqual(app.experiment_fingerprint(str(exp)), fp)
        # Files outside the upload folders (note, upload_state.json) do not count.
        _touch(exp / "experiment_note.txt", "changed")
        app.write_upload_state(exp, status="uploaded")
        self.assertEqual(app.experiment_fingerprint(exp), fp)
        _touch(exp / "detection_results" / "v.mp4.csv", "video_name,Label\nv.mp4,Kelp\n")
        fp2 = app.experiment_fingerprint(exp)
        self.assertNotEqual(fp2, fp)
        # A rename changes it too (the relative path is hashed).
        os.rename(exp / "detection_results" / "v.mp4.csv", exp / "detection_results" / "w.mp4.csv")
        self.assertNotEqual(app.experiment_fingerprint(exp), fp2)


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
            n = app.add_experiment_to_zip(z, str(exp))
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
        img = cv2.imdecode(np.frombuffer(app._downscale_image_bytes(str(p)), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(img.shape[:2], (480, 1920))
        self.assertIsNone(app._downscale_image_bytes(str(self.tmp / "missing.jpg")))
        _touch(self.tmp / "bad.jpg", "not an image")
        self.assertIsNone(app._downscale_image_bytes(str(self.tmp / "bad.jpg")))


class UploadExperimentTest(TmpDirTest):
    URL = "https://example.invalid/upload"

    def _resp(self, code):
        return mock.Mock(status_code=code)

    def _run(self, codes, **kw):
        exp = _make_experiment(self.tmp)
        sleeps, statuses = [], []
        side = [c if isinstance(c, Exception) else self._resp(c) for c in codes]
        with mock.patch.object(app.requests, "post", side_effect=side) as post:
            result = app.upload_experiment(self.URL, exp, status_cb=statuses.append,
                                           sleep=sleeps.append, **kw)
        return exp, result, post, sleeps, statuses

    def test_success_first_try(self):
        exp, (ok, msg), post, sleeps, statuses = self._run([200])
        self.assertEqual((ok, msg), (True, "Folder uploaded successfully"))
        self.assertEqual(post.call_count, 1)
        args, kwargs = post.call_args
        self.assertEqual(args, (self.URL,))
        self.assertEqual(kwargs["timeout"], app.UPLOAD_TIMEOUT_S)
        self.assertEqual(kwargs["files"]["file"][0], "09252025_110653.zip")
        self.assertEqual(sleeps, [])
        state = app.read_upload_state(exp)
        self.assertEqual(state["status"], "uploaded")
        self.assertEqual(state["attempts"], 1)
        self.assertEqual(state["fingerprint"], app.experiment_fingerprint(exp))
        self.assertTrue(statuses[0].startswith("Preparing 09252025_110653"))

    def test_retries_5xx_and_timeouts_with_backoff(self):
        exp, (ok, _), post, sleeps, _ = self._run(
            [500, app.requests.Timeout("slow"), 429, 200])
        self.assertTrue(ok)
        self.assertEqual(post.call_count, 4)
        self.assertEqual(len(sleeps), 3)
        for got, base in zip(sleeps, (2.0, 4.0, 8.0)):
            self.assertGreaterEqual(got, base)
            self.assertLess(got, base + 1.0)
        self.assertEqual(app.read_upload_state(exp)["attempts"], 4)

    def test_gives_up_after_max_attempts(self):
        exp, (ok, msg), post, sleeps, _ = self._run([503] * app.UPLOAD_MAX_ATTEMPTS)
        self.assertFalse(ok)
        self.assertEqual(msg, f"Upload failed after {app.UPLOAD_MAX_ATTEMPTS} attempt(s): HTTP 503")
        self.assertEqual(post.call_count, app.UPLOAD_MAX_ATTEMPTS)
        state = app.read_upload_state(exp)
        self.assertEqual((state["status"], state["last_error"]), ("failed", "HTTP 503"))

    def test_4xx_fails_at_once(self):
        exp, (ok, msg), post, sleeps, _ = self._run([413])
        self.assertFalse(ok)
        self.assertIn("HTTP 413 (experiment is larger than the upload endpoint accepts)", msg)
        self.assertEqual((post.call_count, sleeps), (1, []))

    def test_skip_if_unchanged(self):
        exp, (ok, _), _, _, _ = self._run([200])
        with mock.patch.object(app.requests, "post") as post:
            ok, msg = app.upload_experiment(self.URL, exp, skip_if_unchanged=True, sleep=lambda s: None)
        self.assertEqual((ok, msg), (True, "Already uploaded (no changes since the last upload)"))
        post.assert_not_called()
        # A change since the last upload sends it again.
        _touch(exp / "detection_results" / "v.mp4.csv", "video_name,Label\nv.mp4,Kelp\n")
        with mock.patch.object(app.requests, "post", return_value=self._resp(200)) as post:
            ok, _ = app.upload_experiment(self.URL, exp, skip_if_unchanged=True, sleep=lambda s: None)
        self.assertTrue(ok)
        post.assert_called_once()

    def test_relabels_yolo_before_zipping(self):
        exp = _make_experiment(self.tmp)
        _touch(exp / "detection_results" / "v.mp4.csv", "video_name,Track Id,Label\nv.mp4,1,Kelp\n")
        with mock.patch.object(app.requests, "post", return_value=self._resp(200)):
            ok, _ = app.upload_experiment(self.URL, exp, sleep=lambda s: None)
        self.assertTrue(ok)
        self.assertEqual((exp / "shark_frames" / "v.mp4_1" / "frame_0000.txt").read_text(),
                         "1 0.5 0.5 0.1 0.1\n")

    def test_no_temp_zip_left_behind(self):
        before = set(os.listdir(tempfile.gettempdir()))
        self._run([200])
        leftover = {n for n in set(os.listdir(tempfile.gettempdir())) - before
                    if n.startswith("sharkeye_09252025_110653_")}
        self.assertEqual(leftover, set())


if __name__ == "__main__":
    unittest.main()
