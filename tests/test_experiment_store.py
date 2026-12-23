"""Unit tests for ExperimentStore (src/sharkeye/storage/experiment.py, refactor step 4).

Run from the repo root:  python -m unittest discover -s tests
pandas + numpy only; no Qt, torch or weights. Every test works in a temp results folder
and covers both a schema-2 CSV and a legacy CSV written before the review columns.
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import pandas as pd
    import review_status as rs
    from sharkeye.storage.experiment import (
        ExperimentStore, detection_results_dir, LABEL_SAVED, LABEL_MISSING_CSV,
        LABEL_MISSING_COLUMNS, LABEL_TRACK_NOT_FOUND,
    )
except ImportError as e:  # pragma: no cover
    pd = None
    _IMPORT_ERROR = e

EXP = "09252025_110653"
CSV = "DJI_0001.MP4.csv"
LEGACY_HEADER = ['video_name', 'Flight Location', 'Drone', 'Altitude', 'Track Id', 'Length (ft)',
                 'Highest Conf Timestamp', 'Longest Length Timestamp', 'Highest Confidence',
                 'Average Confidence', 'Lowest Confidence', 'Longest Length',
                 'Highest Confidence Length', 'Number of Detections', 'Meets Thresholds',
                 'Confidence of Longest Length', 'Label', 'manual_length_px', 'manual_length_ft']


def _row(track_id, label="Shark", drone="DJI Mavic 3", altitude=40, schema2=False):
    row = {k: "" for k in LEGACY_HEADER}
    row.update({'video_name': '/Users/x/DJI_0001.MP4', 'Track Id': track_id,
                'Length (ft)': 6.1, 'Highest Confidence Length': 6.1,
                'Highest Confidence': 0.9, 'Meets Thresholds': True,
                'Confidence of Longest Length': 0.9, 'Label': label,
                'Drone': drone, 'Altitude': altitude})
    if schema2:
        row.update(rs.new_track_fields(True, "best.pt@abc", "dev"))
        row['Label'] = label
    return row


def _write(path, rows, schema2=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = LEGACY_HEADER + (rs.REVIEW_COLUMNS if schema2 else [])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)


@unittest.skipIf(pd is None, "needs pandas + numpy")
class ExperimentStoreTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = ExperimentStore(self.root)
        self.exp_dir = self.root / EXP
        self.csv_path = self.exp_dir / "detection_results" / CSV

    def tearDown(self):
        self._tmp.cleanup()

    def _touch_track_files(self, track_id):
        for folder, ext in (("frames", "jpg"), ("bounding_boxes", "jpg"), ("masks", "jpg"),
                            ("tracking_gifs", "mp4")):
            d = self.exp_dir / folder
            d.mkdir(parents=True, exist_ok=True)
            (d / f"DJI_0001.MP4_{track_id}.{ext}").write_bytes(b"x")

    # -- paths ------------------------------------------------------------------
    def test_paths(self):
        self.assertEqual(self.store.experiment_dir(EXP), self.exp_dir)
        self.assertEqual(self.store.detection_csv_path(EXP, CSV), self.csv_path)
        self.assertEqual(self.store.subdir(EXP, "frames"), self.exp_dir / "frames")
        self.assertEqual(detection_results_dir("/a/b"), "/a/b/detection_results")
        store, name = ExperimentStore.for_dir(self.exp_dir)
        self.assertEqual((store.root, name), (self.root, EXP))

    def test_list_experiments_newest_first_and_valid_only(self):
        _write(self.root / "01012025_000000" / "detection_results" / "a.csv", [_row(1)])
        _write(self.root / "12312025_235959" / "detection_results" / "a.csv", [_row(1)])
        (self.root / "02022025_000000" / "detection_results").mkdir(parents=True)  # empty
        (self.root / "logs").mkdir()
        self.assertEqual(self.store.list_experiments(), ["12312025_235959", "01012025_000000"])

    def test_list_detection_csvs_sorted_csv_only(self):
        _write(self.exp_dir / "detection_results" / "b.mp4.csv", [_row(1)])
        _write(self.exp_dir / "detection_results" / "a.mp4.CSV", [_row(1)])
        (self.exp_dir / "detection_results" / "notes.txt").write_text("x")
        self.assertEqual([p.name for p in self.store.list_detection_csvs(EXP)],
                         ["a.mp4.CSV", "b.mp4.csv"])
        with self.assertRaises(FileNotFoundError):
            self.store.list_detection_csvs("missing")

    # -- reading ---------------------------------------------------------------------
    def test_legacy_csv_reads_without_review_columns(self):
        _write(self.csv_path, [_row(1), _row(2, label="Dolphin")])
        df = self.store.read_detections(EXP, CSV)
        self.assertNotIn("review_status", df.columns)
        self.assertEqual(list(df["Track Id"]), [1, 2])
        # The review screen reads the missing column as unreviewed.
        self.assertEqual(rs.normalize_review_status(df.iloc[0].get("review_status")),
                         rs.STATUS_UNREVIEWED)
        self.assertEqual(self.store.count_tracks(EXP), (2, True))

    def test_count_tracks_unreadable_csv_is_unreliable(self):
        _write(self.csv_path, [_row(1)])
        (self.exp_dir / "detection_results" / "bad.csv").write_bytes(b"")  # EmptyDataError
        self.assertEqual(self.store.count_tracks(EXP), (1, False))
        self.assertEqual(self.store.count_tracks("missing"), (0, True))

    def test_track_drone_altitude(self):
        _write(self.csv_path, [_row(1), _row(2, drone="", altitude="")])
        self.assertEqual(self.store.track_drone_altitude(EXP, CSV, 1), ("DJI Mavic 3", 40.0))
        self.assertEqual(self.store.track_drone_altitude(EXP, CSV, 2), (None, None))
        self.assertEqual(self.store.track_drone_altitude(EXP, CSV, 9), (None, None))
        self.assertEqual(self.store.track_drone_altitude(EXP, "nope.csv", 1), (None, None))

    # -- manual length ------------------------------------------------------------------
    def test_set_manual_length_legacy_csv(self):
        legacy = {k: v for k, v in _row(1).items()
                  if k not in ("manual_length_px", "manual_length_ft")}
        self.csv_path.parent.mkdir(parents=True)
        pd.DataFrame([legacy, {**legacy, "Track Id": 2}]).to_csv(self.csv_path, index=False)
        self.store.set_manual_length(EXP, CSV, 2, 123.0, 7.5)
        df = pd.read_csv(self.csv_path)
        row = df[df["Track Id"] == 2].iloc[0]
        self.assertEqual((row["manual_length_px"], row["manual_length_ft"], row["Length (ft)"]),
                         (123.0, 7.5, 7.5))
        self.assertEqual(df[df["Track Id"] == 1].iloc[0]["Length (ft)"], 6.1)

    def test_set_manual_length_without_feet_falls_back_to_sam(self):
        r = _row(1, schema2=True)
        r["Length (ft)"] = 9.9
        _write(self.csv_path, [r], schema2=True)
        self.store.set_manual_length(EXP, CSV, 1, 50, None)
        row = pd.read_csv(self.csv_path).iloc[0]
        self.assertEqual(row["manual_length_px"], 50)
        self.assertTrue(pd.isna(row["manual_length_ft"]))
        self.assertEqual(row["Length (ft)"], 6.1)

    def test_set_manual_length_errors(self):
        with self.assertRaises(FileNotFoundError):
            self.store.set_manual_length(EXP, CSV, 1, 1, 1)
        _write(self.csv_path, [_row(1)])
        with self.assertRaises(ValueError):
            self.store.set_manual_length(EXP, CSV, 5, 1, 1)

    # -- labels ---------------------------------------------------------------------------
    def test_set_track_label_legacy_csv_adds_review_columns(self):
        _write(self.csv_path, [_row(1), _row(2)])
        outcome, path = self.store.set_track_label(EXP, CSV, 2, "Dolphin")
        self.assertEqual((outcome, path), (LABEL_SAVED, self.csv_path))
        df = pd.read_csv(self.csv_path)
        row2 = df[df["Track Id"] == 2].iloc[0]
        self.assertEqual((row2["Label"], row2["review_status"]), ("Dolphin", rs.STATUS_RELABELLED))
        # The untouched legacy row gets the column filled as unreviewed.
        self.assertEqual(df[df["Track Id"] == 1].iloc[0]["review_status"], rs.STATUS_UNREVIEWED)

    def test_set_track_label_same_label_confirms(self):
        _write(self.csv_path, [_row(1, schema2=True)], schema2=True)
        self.assertEqual(self.store.set_track_label(EXP, CSV, 1, "Shark")[0], LABEL_SAVED)
        self.assertEqual(pd.read_csv(self.csv_path).iloc[0]["review_status"], rs.STATUS_CONFIRMED)

    def test_set_track_label_outcomes(self):
        self.assertEqual(self.store.set_track_label(EXP, CSV, 1, "Shark")[0], LABEL_MISSING_CSV)
        self.csv_path.parent.mkdir(parents=True)
        pd.DataFrame([{"Track Id": 1}]).to_csv(self.csv_path, index=False)
        self.assertEqual(self.store.set_track_label(EXP, CSV, 1, "Shark")[0], LABEL_MISSING_COLUMNS)
        _write(self.csv_path, [_row(1)])
        self.assertEqual(self.store.set_track_label(EXP, CSV, 7, "Shark")[0], LABEL_TRACK_NOT_FOUND)

    def test_confirm_unreviewed_tracks_legacy(self):
        _write(self.csv_path, [_row(1), _row(2, label=rs.LOW_CONFIDENCE_LABEL)])
        self.assertEqual(self.store.confirm_unreviewed_tracks(EXP), 1)

    # -- delete ---------------------------------------------------------------------------
    def test_delete_track_archives_row_and_files(self):
        _write(self.csv_path, [_row(1), _row(2)])
        self._touch_track_files(1)
        self._touch_track_files(2)
        self.assertFalse(self.store.delete_track(EXP, CSV, 1))
        self.assertEqual(list(pd.read_csv(self.csv_path)["Track Id"]), [2])
        self.assertFalse(list(self.exp_dir.glob("*/DJI_0001.MP4_1.*")))
        self.assertEqual(len(list(self.exp_dir.glob("*/DJI_0001.MP4_2.*"))), 4)
        deleted = self.store.read_deleted_tracks(EXP, CSV)
        self.assertEqual(list(deleted["Track Id"]), [1])
        self.assertEqual(deleted.iloc[0]["review_status"], rs.STATUS_DELETED)

    def test_delete_last_track_of_a_video_removes_its_csv(self):
        _write(self.csv_path, [_row(1)])
        _write(self.exp_dir / "detection_results" / "other.MP4.csv", [_row(5)])
        self.assertFalse(self.store.delete_track(EXP, CSV, 1))
        self.assertFalse(self.csv_path.exists())
        self.assertEqual(list(self.store.read_deleted_tracks(EXP, CSV)["Track Id"]), [1])

    def test_delete_last_track_of_experiment_removes_folder(self):
        _write(self.csv_path, [_row(1)])
        self._touch_track_files(1)
        self.assertTrue(self.store.delete_track(EXP, CSV, 1))
        self.assertFalse(self.exp_dir.exists())

    def test_delete_does_not_wipe_experiment_on_unreadable_csv(self):
        _write(self.csv_path, [_row(1)])
        (self.exp_dir / "detection_results" / "bad.csv").write_bytes(b"")
        self.assertFalse(self.store.delete_track(EXP, CSV, 1))
        self.assertTrue(self.exp_dir.is_dir())
        self.assertFalse(self.csv_path.exists())

    def test_read_deleted_tracks_empty(self):
        self.assertTrue(self.store.read_deleted_tracks(EXP, CSV).empty)

    # -- notes ----------------------------------------------------------------------------
    def test_notes(self):
        _write(self.csv_path, [_row(1)])
        self.assertEqual(self.store.read_note(EXP), "DJI_0001.MP4")  # default from CSV names
        self.store.write_note(EXP, "  transect 3 ")
        self.assertEqual(self.store.read_note(EXP), "transect 3")
        self.assertTrue(self.store.display_name(EXP).endswith("— transect 3"))


if __name__ == "__main__":
    unittest.main()
