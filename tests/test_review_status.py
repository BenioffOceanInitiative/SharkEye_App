"""Unit tests for the detection_results review-status format (schema 2).

Run from the repo root:  python -m unittest discover -s tests
Needs pandas + numpy (the app's own deps); does not need Qt or model weights. The
upload relabel and the CSV writer are imported from src/sharkeye/ (refactor step 1).
"""
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import review_status as rs  # noqa: E402
from unittest import mock  # noqa: E402

try:
    import numpy as np
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None

LEGACY_HEADER = ['video_name', 'Flight Location', 'Drone', 'Altitude', 'Track Id', 'Length (ft)',
                 'Highest Conf Timestamp', 'Longest Length Timestamp', 'Highest Confidence',
                 'Average Confidence', 'Lowest Confidence', 'Longest Length',
                 'Highest Confidence Length', 'Number of Detections', 'Meets Thresholds',
                 'Confidence of Longest Length', 'Label', 'manual_length_px', 'manual_length_ft']


def _legacy_row(track_id, label="Shark", meets=True, conf=0.9):
    row = {k: "" for k in LEGACY_HEADER}
    row.update({'video_name': '/Users/x/DJI_0001.MP4', 'Track Id': track_id, 'Length (ft)': 6.1,
                'Highest Confidence': conf, 'Meets Thresholds': meets,
                'Confidence of Longest Length': conf, 'Label': label})
    return row


def _write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class PureFormatTests(unittest.TestCase):
    def test_normalize_status(self):
        self.assertEqual(rs.normalize_review_status(None), "unreviewed")
        self.assertEqual(rs.normalize_review_status(float("nan")), "unreviewed")
        self.assertEqual(rs.normalize_review_status(" Confirmed "), "confirmed")
        self.assertEqual(rs.normalize_review_status("relabeled"), "relabelled")
        self.assertEqual(rs.normalize_review_status("rejected"), "deleted")
        self.assertEqual(rs.normalize_review_status("bogus"), "unreviewed")

    def test_human_checked(self):
        self.assertTrue(rs.is_human_checked("confirmed"))
        self.assertTrue(rs.is_human_checked("relabelled"))
        self.assertFalse(rs.is_human_checked("unreviewed"))
        self.assertFalse(rs.is_human_checked("deleted"))
        self.assertFalse(rs.is_human_checked(None))

    def test_initial_label_sub_threshold_is_not_shark(self):
        self.assertEqual(rs.initial_label(True), "Shark")
        self.assertEqual(rs.initial_label("True"), "Shark")
        for v in (False, "False", "", None, float("nan")):
            self.assertEqual(rs.initial_label(v), rs.LOW_CONFIDENCE_LABEL)

    def test_new_track_fields(self):
        f = rs.new_track_fields(False, "w.pt@sha256:abc", "macOS@1234")
        self.assertEqual(f["Label"], rs.LOW_CONFIDENCE_LABEL)
        self.assertEqual(f["model_label"], rs.LOW_CONFIDENCE_LABEL)
        self.assertEqual(f["review_status"], "unreviewed")
        self.assertEqual(f["reviewed_at"], "")
        self.assertEqual(f["schema_version"], rs.SCHEMA_VERSION)
        self.assertEqual(set(f) - {"Label"}, set(rs.REVIEW_COLUMNS))

    def test_status_after_label_change(self):
        self.assertEqual(rs.status_after_label_change("Shark", "Kelp"), "relabelled")
        self.assertEqual(rs.status_after_label_change(rs.LOW_CONFIDENCE_LABEL, "Shark"), "relabelled")
        self.assertEqual(rs.status_after_label_change("Shark", "Shark"), "confirmed")
        self.assertEqual(rs.status_after_label_change("Shark", rs.LOW_CONFIDENCE_LABEL), "unreviewed")

    def test_status_on_confirm_all(self):
        self.assertEqual(rs.status_on_confirm_all("", "Shark"), "confirmed")
        self.assertEqual(rs.status_on_confirm_all("unreviewed", rs.LOW_CONFIDENCE_LABEL), "unreviewed")
        self.assertEqual(rs.status_on_confirm_all("relabelled", "Kelp"), "relabelled")
        self.assertEqual(rs.status_on_confirm_all(None, None), "unreviewed")

    def test_order_low_confidence_first_is_stable(self):
        rows = [{"id": 1, "confidence": 0.9}, {"id": 2, "confidence": 0.3},
                {"id": 3, "confidence": 0.9}, {"id": 4, "confidence": None},
                {"id": 5, "confidence": 0.3}]
        low = [r["id"] for r in rs.order_review_rows(rows, rs.ORDER_LOW_CONFIDENCE_FIRST)]
        self.assertEqual(low, [4, 2, 5, 1, 3])
        orig = [r["id"] for r in rs.order_review_rows(rows, rs.ORDER_ORIGINAL)]
        self.assertEqual(orig, [1, 2, 3, 4, 5])
        self.assertEqual(rs.DEFAULT_REVIEW_ORDER, rs.ORDER_LOW_CONFIDENCE_FIRST)

    def test_group_review_rows_orders_within_each_video(self):
        rows = [{"video_path": "b.mp4", "track_id": 3, "confidence": 0.8},
                {"video_path": "a.mp4", "track_id": 2, "confidence": 0.4},
                {"video_path": "b.mp4", "track_id": 1, "confidence": 0.9},
                {"video_path": "a.mp4", "track_id": 1, "confidence": 0.7},
                {"video_path": "b.mp4", "track_id": 2, "confidence": 0.2}]
        low = rs.group_review_rows(rows, rs.ORDER_LOW_CONFIDENCE_FIRST)
        self.assertEqual([(v, [r["track_id"] for r in rs_]) for v, rs_ in low],
                         [("b.mp4", [2, 3, 1]), ("a.mp4", [2, 1])])  # videos keep first-seen order
        seen = rs.group_review_rows(rows, rs.ORDER_SEEN_IN_VIDEO)
        self.assertEqual([(v, [r["track_id"] for r in rs_]) for v, rs_ in seen],
                         [("b.mp4", [1, 2, 3]), ("a.mp4", [1, 2])])
        # The stored value of "Order seen in video" is still the old "original".
        self.assertEqual(rs.ORDER_SEEN_IN_VIDEO, "original")
        self.assertIn("original", rs.REVIEW_ORDERS)
        self.assertEqual(rs.group_review_rows([], rs.ORDER_SEEN_IN_VIDEO), [])

    def test_count_unreviewed(self):
        self.assertEqual(rs.count_unreviewed(["confirmed", "", None, "unreviewed", "deleted"]), 3)

    def test_versions(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "best.pt"
            p.write_bytes(b"weights")
            v = rs.model_version_string(p)
            self.assertTrue(v.startswith("best.pt@sha256:"))
            self.assertEqual(len(v.split(":")[1]), 12)
            self.assertEqual(rs.model_version_string(Path(d) / "missing.pt"), "missing.pt")
        self.assertEqual(rs.app_version_string(None), "dev")
        self.assertEqual(rs.app_version_string({"os": "macOS", "commit": "0123456789abcdef"}),
                         "macOS@0123456789ab")


@unittest.skipIf(pd is None, "pandas not installed")
class ExperimentFolderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.exp = Path(self._tmp.name) / "12232026_120000"
        self.det = self.exp / "detection_results"

    def tearDown(self):
        self._tmp.cleanup()

    def test_legacy_csv_reads_as_unreviewed_and_gains_columns(self):
        _write_csv(self.det / "a.MP4.csv", LEGACY_HEADER, [_legacy_row(1), _legacy_row(2, "Kelp")])
        df = pd.read_csv(self.det / "a.MP4.csv")
        rs.ensure_review_columns(df)
        self.assertEqual(list(df["review_status"]), ["unreviewed", "unreviewed"])
        self.assertEqual(list(df.columns[:len(LEGACY_HEADER)]), LEGACY_HEADER)
        self.assertEqual(list(df.columns[len(LEGACY_HEADER):]), rs.REVIEW_COLUMNS)

    def test_confirm_all_on_legacy_csv(self):
        rows = [_legacy_row(1), _legacy_row(2, rs.LOW_CONFIDENCE_LABEL, meets=False, conf=0.3)]
        _write_csv(self.det / "a.MP4.csv", LEGACY_HEADER, rows)
        n = rs.confirm_unreviewed_tracks(self.exp, when="2026-12-23T00:00:00Z")
        self.assertEqual(n, 1)
        out = _read_csv(self.det / "a.MP4.csv")
        self.assertEqual([r["review_status"] for r in out], ["confirmed", "unreviewed"])
        self.assertEqual(out[0]["reviewed_at"], "2026-12-23T00:00:00Z")
        self.assertEqual(out[1]["reviewed_at"], "")
        # Old columns and values survive the rewrite.
        self.assertEqual(out[0]["Label"], "Shark")
        self.assertEqual(out[0]["Track Id"], "1")
        # A second confirm changes nothing.
        self.assertEqual(rs.confirm_unreviewed_tracks(self.exp), 0)

    def test_mark_rows_relabel(self):
        _write_csv(self.det / "a.MP4.csv", LEGACY_HEADER, [_legacy_row(1), _legacy_row(2)])
        df = pd.read_csv(self.det / "a.MP4.csv")
        mask = df["Track Id"].astype(int) == 2
        df["Label"] = df["Label"].astype(object)
        rs.mark_rows(df, mask, rs.status_after_label_change("Shark", "Boat"), "T")
        df.loc[mask, "Label"] = "Boat"
        df.to_csv(self.det / "a.MP4.csv", index=False)
        out = _read_csv(self.det / "a.MP4.csv")
        self.assertEqual([(r["Label"], r["review_status"], r["reviewed_at"]) for r in out],
                         [("Shark", "unreviewed", ""), ("Boat", "relabelled", "T")])

    def test_archive_deleted_track(self):
        _write_csv(self.det / "a.MP4.csv", LEGACY_HEADER, [_legacy_row(1), _legacy_row(2)])
        self.assertTrue(rs.archive_deleted_track(self.exp, "a.MP4.csv", 2, when="T"))
        self.assertTrue(rs.archive_deleted_track(self.exp, "a.MP4.csv", 2, when="T2"))  # idempotent
        self.assertTrue(rs.archive_deleted_track(self.exp, "a.MP4.csv", 1, when="T3"))
        self.assertFalse(rs.archive_deleted_track(self.exp, "a.MP4.csv", 99))
        out = _read_csv(self.exp / rs.DELETED_TRACKS_DIR / "a.MP4.csv")
        self.assertEqual([(r["Track Id"], r["review_status"], r["reviewed_at"]) for r in out],
                         [("2", "deleted", "T2"), ("1", "deleted", "T3")])
        by_track = rs.review_rows_by_track(self.exp)
        self.assertEqual(by_track[("a.MP4", "2")], ("Shark", "deleted"))

    def test_refresh_yolo_labels_stamps_meta(self):
        from sharkeye.services.upload import refresh_yolo_labels_from_csv
        header = LEGACY_HEADER + rs.REVIEW_COLUMNS
        r1 = {**_legacy_row(1), **rs.new_track_fields(True)}
        r2 = {**_legacy_row(2), **rs.new_track_fields(False)}
        r3 = {**_legacy_row(3, "Kelp"), **rs.new_track_fields(True), "Label": "Kelp",
              "review_status": "relabelled"}
        _write_csv(self.det / "a.MP4.csv", header, [r1, r2, r3])
        for tid in (1, 2, 3, 4):  # 4: no CSV row (deleted before schema 2)
            d = self.exp / "shark_frames" / f"a.MP4_{tid}"
            d.mkdir(parents=True)
            (d / "frame_0000.txt").write_text("0 0.5 0.5 0.1 0.1\n")
            (d / "frame_0001.txt").write_text("")
            (d / "meta.json").write_text(json.dumps({"track_id": tid}))
        refresh_yolo_labels_from_csv(str(self.exp))

        def state(tid):
            d = self.exp / "shark_frames" / f"a.MP4_{tid}"
            meta = json.loads((d / "meta.json").read_text())
            return ((d / "frame_0000.txt").read_text().split()[0], meta["label"],
                    meta["review_status"], meta["human_checked"], (d / "frame_0001.txt").read_text())

        self.assertEqual(state(1), ("0", "Shark", "unreviewed", False, ""))
        self.assertEqual(state(2), ("2", rs.LOW_CONFIDENCE_LABEL, "unreviewed", False, ""))
        self.assertEqual(state(3), ("1", "Kelp", "relabelled", True, ""))
        self.assertEqual(state(4), ("2", None, "deleted", False, ""))

    def test_gui_csv_writer_output(self):
        class _Tracker:
            @staticmethod
            def _format_timestamp(ms):
                return str(ms)

            def is_significant_track(self, track):
                return track["sig"]

        from sharkeye.storage import experiment

        def track(sig, conf):
            return {"sig": sig, "longest_length": 5.0, "best_timestamp": 1, "longest_timestamp": 2,
                    "confidences": [conf], "best_length": 4.0, "longest_conf": conf}

        self.det.mkdir(parents=True)
        with mock.patch.object(experiment, "CustomTracker", _Tracker):
            experiment.write_detections_csv(
                {1: track(True, 0.9), 2: track(False, 0.2)}, str(self.det), tracker=_Tracker(),
                video_path="/videos/DJI_0001.MP4", flight_location="Beach",
                drone_type="Air 2S", altitude=40, model_path=str(self.exp / "nope.pt"),
                build_info={"os": "macOS", "commit": "abcdef0123456789"})
        out = _read_csv(self.det / "DJI_0001.MP4.csv")
        self.assertEqual(list(out[0].keys())[:len(LEGACY_HEADER)], LEGACY_HEADER)
        self.assertEqual([(r["Label"], r["model_label"], r["review_status"]) for r in out],
                         [("Shark", "Shark", "unreviewed"),
                          (rs.LOW_CONFIDENCE_LABEL, rs.LOW_CONFIDENCE_LABEL, "unreviewed")])
        self.assertEqual(out[0]["model_version"], "nope.pt")
        self.assertEqual(out[0]["app_version"], "macOS@abcdef012345")
        self.assertEqual(out[0]["schema_version"], "2")


if __name__ == "__main__":
    unittest.main()
