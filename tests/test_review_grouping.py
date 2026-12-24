"""Review track list grouped by video (2026-12-24): the real ReviewPage, offscreen.

Seeds two experiments in the isolated results folder: one with a single video (the
golden example_footage row) and one with two videos (that row + three sharks of a
second video). Checks the grouping and the per-video counts, that the sort order
applies within each video, that selecting a shark (or a video) plays the right clip,
keyboard and J/K navigation across videos, delete, label edit, collapse surviving a
re-render, and the "Order seen in video" option keeping the stored value "original".

Same isolation and skip rules as test_app_boot (tests/qt_isolation.py).
"""
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import qt_isolation  # noqa: E402

GOLDEN = HERE / "golden" / "example_footage"
ONE_VIDEO = "12222026_090000"
TWO_VIDEOS = "12222026_100000"
OTHER = "other_clip.mp4"
# Second video's sharks: track id -> (confidence of longest length, review_status)
OTHER_TRACKS = {1: (0.91, "confirmed"), 2: (0.42, "unreviewed"), 3: (0.70, "unreviewed")}


class ReviewGroupingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ok, why = qt_isolation.qt_stack_available()
        if not ok:
            raise unittest.SkipTest(why)
        cls.app_mod, cls.tmp = qt_isolation.import_app()
        import pandas as pd
        from PyQt6.QtWidgets import QApplication, QMessageBox

        cls.qapp = QApplication.instance() or QApplication([])
        results = Path(cls.app_mod.get_results_dir())
        cls.exp_dirs = []
        golden_csv = GOLDEN / "detection_results" / "example_footage.mp4.csv"
        for name, with_other in ((ONE_VIDEO, False), (TWO_VIDEOS, True)):
            exp = results / name
            if exp.exists():
                shutil.rmtree(exp)
            det = exp / "detection_results"
            det.mkdir(parents=True)
            shutil.copy(golden_csv, det / golden_csv.name)
            (exp / "tracking_gifs").mkdir()
            cls._clip(exp / "tracking_gifs" / "example_footage.mp4_1.mp4")
            if with_other:
                base = pd.read_csv(golden_csv)
                rows = []
                for tid, (conf, status) in OTHER_TRACKS.items():
                    r = base.iloc[0].copy()
                    r["video_name"] = f"sample_data/{OTHER}"
                    r["Track Id"] = tid
                    r["Confidence of Longest Length"] = conf
                    r["review_status"] = status
                    rows.append(r)
                    cls._clip(exp / "tracking_gifs" / f"{OTHER}_{tid}.mp4")
                pd.DataFrame(rows).to_csv(det / f"{OTHER}.csv", index=False)
            cls.exp_dirs.append(exp)

        mw = cls.app_mod.MainWindow
        cls.question_answer = QMessageBox.StandardButton.Yes
        cls._patches = [
            mock.patch.object(mw, "_start_model_loading", lambda self: None),
            mock.patch.object(mw, "check_for_update", lambda self: None),
            mock.patch.object(mw, "sync_help_docs", lambda self: None),
            mock.patch.object(mw, "_offer_pending_upload_retry", lambda self: None),
            mock.patch.object(QMessageBox, "question",
                              staticmethod(lambda *a, **k: cls.question_answer)),
            mock.patch.object(QMessageBox, "information",
                              staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)),
            mock.patch.object(QMessageBox, "warning",
                              staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)),
        ]
        for p in cls._patches:
            p.start()
        cls.window = mw()
        cls.window.resize(1280, 800)
        cls.window.show()
        cls.page = cls.window.review_page
        cls.played = []
        cls.page.frame_player.set_video = lambda path, *a, **k: cls.played.append(path)
        cls.pump()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.window.close()
            cls.window.deleteLater()
            cls.pump()
        finally:
            for p in reversed(cls._patches):
                p.stop()
            for exp in cls.exp_dirs:
                shutil.rmtree(exp, ignore_errors=True)

    @staticmethod
    def _clip(path, n=3):
        import cv2
        import numpy as np
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 36))
        for _ in range(n):
            out.write(np.zeros((36, 64, 3), np.uint8))
        out.release()

    @classmethod
    def pump(cls, n=5):
        for _ in range(n):
            cls.qapp.processEvents()

    # --- helpers -------------------------------------------------------------------

    def open_experiment(self, name, order=None):
        import review_status as rs
        page = self.page
        page.historical_label_changes = {}
        page._collapsed_videos = set()
        page.edit_mode = False
        combo = page.review_order_combo
        combo.blockSignals(True)
        combo.setCurrentIndex(combo.findData(order or rs.ORDER_LOW_CONFIDENCE_FIRST))
        combo.blockSignals(False)
        self.window.go_to_review_history()
        page.setup_review_dropdown(select_experiment=name)
        page.render_historical_experiments()
        self.pump()
        return page.historical_items

    def ids(self, video_item):
        return [int(video_item.child(j).text(0)) for j in range(video_item.childCount())]

    def videos(self, tree):
        return {tree.track_info(v.child(0))["video_basename"]: v for v in tree.video_items()}

    # --- tests ---------------------------------------------------------------------

    def test_one_video(self):
        tree = self.open_experiment(ONE_VIDEO)
        self.assertEqual(tree.topLevelItemCount(), 1)
        video = tree.topLevelItem(0)
        self.assertTrue(tree.is_video(video))
        self.assertTrue(video.isExpanded())
        self.assertTrue(video.isFirstColumnSpanned())
        self.assertEqual(video.text(0), "example_footage.mp4  ·  1 shark  ·  1 unreviewed")
        self.assertEqual(self.ids(video), [1])
        self.assertIs(tree.current_track(), video.child(0))
        self.assertTrue(self.played[-1].endswith("example_footage.mp4_1.mp4"))
        self.assertEqual(self.page.unreviewed_count_label.text(), "1 of 1 tracks unreviewed")

    def test_grouping_and_counts(self):
        tree = self.open_experiment(TWO_VIDEOS)
        self.assertEqual(tree.topLevelItemCount(), 2)
        self.assertEqual(tree.track_count(), 4)
        names = [tree.track_info(v.child(0))["video_basename"] for v in tree.video_items()]
        self.assertEqual(names, ["example_footage.mp4", OTHER])  # CSV listing order
        vids = self.videos(tree)
        self.assertEqual(vids[OTHER].text(0), f"{OTHER}  ·  3 sharks  ·  2 unreviewed")
        self.assertTrue(all(v.isExpanded() for v in tree.video_items()))
        # The video name is shown once, on its row; shark rows show the ID only.
        for track in tree.track_items():
            self.assertTrue(track.text(0).isdigit())
        self.assertEqual(self.page.unreviewed_count_label.text(), "3 of 4 tracks unreviewed")

    def test_sort_within_video(self):
        import review_status as rs
        tree = self.open_experiment(TWO_VIDEOS, rs.ORDER_LOW_CONFIDENCE_FIRST)
        self.assertEqual(self.ids(self.videos(tree)[OTHER]), [2, 3, 1])
        # Switching the order re-renders; videos keep their order, sharks re-sort.
        combo = self.page.review_order_combo
        combo.setCurrentIndex(combo.findData(rs.ORDER_SEEN_IN_VIDEO))
        self.pump()
        tree = self.page.historical_items
        self.assertEqual(self.ids(self.videos(tree)[OTHER]), [1, 2, 3])
        self.assertEqual(tree.track_info(tree.topLevelItem(0).child(0))["video_basename"],
                         "example_footage.mp4")
        self.assertEqual(self.window.settings_obj.review_order, "original")
        combo.setCurrentIndex(combo.findData(rs.ORDER_LOW_CONFIDENCE_FIRST))
        self.pump()

    def test_order_option_wording_and_stored_value(self):
        import review_status as rs
        combo = self.page.review_order_combo
        i = combo.findData("original")
        self.assertGreaterEqual(i, 0)
        self.assertEqual(combo.itemText(i), "Order seen in video")
        self.assertEqual(rs.ORDER_SEEN_IN_VIDEO, "original")
        self.assertEqual(combo.findText("Original order"), -1)

    def test_select_track_plays_it(self):
        tree = self.open_experiment(TWO_VIDEOS)
        other = self.videos(tree)[OTHER]
        track3 = next(other.child(j) for j in range(other.childCount())
                      if other.child(j).text(0) == "3")
        tree.setCurrentItem(track3)
        self.pump()
        self.assertTrue(self.played[-1].endswith(f"{OTHER}_3.mp4"), self.played[-1])
        self.assertIs(self.page.label_combo, tree.itemWidget(track3, 4))

    def test_select_video_selects_first_shark(self):
        tree = self.open_experiment(TWO_VIDEOS)
        other = self.videos(tree)[OTHER]
        tree.setCurrentItem(other)
        self.pump()
        self.assertIs(tree.current_track(), other.child(0))
        self.assertTrue(self.played[-1].endswith(f"{OTHER}_2.mp4"))  # lowest confidence
        # Clicking the row again (its first shark already selected) stays on that video.
        tree.setCurrentItem(other)
        self.pump()
        self.assertIs(tree.current_track(), other.child(0))

    def test_keyboard_navigation_across_videos(self):
        from PyQt6.QtCore import Qt
        from PyQt6.QtTest import QTest
        tree = self.open_experiment(TWO_VIDEOS)
        first = tree.topLevelItem(0).child(0)
        other = tree.topLevelItem(1)
        tree.setFocus()
        tree.select_track(first)
        QTest.keyClick(tree, Qt.Key.Key_Down)   # lands on the video row -> its first shark
        self.pump()
        self.assertIs(tree.current_track(), other.child(0))
        QTest.keyClick(tree, Qt.Key.Key_Down)
        self.pump()
        self.assertIs(tree.current_track(), other.child(1))
        QTest.keyClick(tree, Qt.Key.Key_Up)
        QTest.keyClick(tree, Qt.Key.Key_Up)     # past the video row, to the shark above
        self.pump()
        self.assertIs(tree.current_track(), first)
        # J / K step through sharks in display order, across videos.
        self.page._select_adjacent_detection(1)
        self.assertIs(tree.current_track(), other.child(0))
        self.page._select_adjacent_detection(-1)
        self.assertIs(tree.current_track(), first)
        self.assertTrue(self.played[-1].endswith("example_footage.mp4_1.mp4"))

    def test_label_edit(self):
        tree = self.open_experiment(TWO_VIDEOS)
        self.page.toggle_edit_state(True)
        other = self.videos(tree)[OTHER]
        track = other.child(0)  # id 2, unreviewed
        combo = tree.itemWidget(track, 4)
        self.assertTrue(combo.isEnabled())
        new = next(combo.itemText(i) for i in range(combo.count())
                   if combo.itemText(i) != combo.currentText())
        combo.setCurrentText(new)
        self.pump()
        key = tree.track_key(track)
        self.assertEqual(self.page.historical_label_changes[key], new)
        self.assertEqual(other.text(0), f"{OTHER}  ·  3 sharks  ·  1 unreviewed")
        self.assertEqual(self.page.unreviewed_count_label.text(), "2 of 4 tracks unreviewed")
        combo.setCurrentText(combo.previous_text)  # back to the saved label: no change
        self.pump()
        self.assertNotIn(key, self.page.historical_label_changes)
        self.page._set_edit_state(False)

    def test_delete(self):
        tree = self.open_experiment(TWO_VIDEOS)
        self.page.toggle_edit_state(True)
        other = self.videos(tree)[OTHER]
        track = other.child(1)  # id 3
        key = tree.track_key(track)
        tree.itemWidget(track, 5).click()
        self.pump()
        self.assertEqual(self.page.historical_label_changes[key], "Delete")
        self.assertEqual(self.ids(other), [2, 1])
        self.assertEqual(other.text(0), f"{OTHER}  ·  2 sharks  ·  1 unreviewed")
        self.assertIs(tree.current_track(), other.child(0))  # the shark above
        # Deleting a video's only shark removes its row too.
        first = tree.topLevelItem(0).child(0)
        tree.itemWidget(first, 5).click()
        self.pump()
        self.assertEqual(tree.topLevelItemCount(), 1)
        self.assertEqual(tree.track_count(), 2)
        self.assertEqual(self.page.unreviewed_count_label.text(), "1 of 2 tracks unreviewed")
        # Nothing was written: deletions wait for Save Changes.
        self.assertTrue((self.exp_dirs[1] / "detection_results" / f"{OTHER}.csv").exists())
        self.page.historical_label_changes = {}
        self.page._set_edit_state(False)

    def test_delete_cancelled_keeps_row(self):
        from PyQt6.QtWidgets import QMessageBox
        tree = self.open_experiment(TWO_VIDEOS)
        self.page.toggle_edit_state(True)
        type(self).question_answer = QMessageBox.StandardButton.No
        try:
            track = tree.topLevelItem(0).child(0)
            tree.itemWidget(track, 5).click()
            self.pump()
        finally:
            type(self).question_answer = QMessageBox.StandardButton.Yes
        self.assertEqual(tree.track_count(), 4)
        self.assertEqual(self.page.historical_label_changes, {})
        self.page._set_edit_state(False)

    def test_collapse_survives_rerender(self):
        import review_status as rs
        tree = self.open_experiment(TWO_VIDEOS)
        tree.topLevelItem(0).setExpanded(False)
        self.pump()
        combo = self.page.review_order_combo
        combo.setCurrentIndex(combo.findData(rs.ORDER_SEEN_IN_VIDEO))
        self.pump()
        tree = self.page.historical_items
        self.assertFalse(tree.topLevelItem(0).isExpanded())
        self.assertTrue(tree.topLevelItem(1).isExpanded())
        combo.setCurrentIndex(combo.findData(rs.ORDER_LOW_CONFIDENCE_FIRST))
        self.pump()

    def test_collapse_video_of_playing_shark(self):
        tree = self.open_experiment(TWO_VIDEOS)
        other = tree.topLevelItem(1)
        tree.select_track(other.child(1))
        self.pump()
        plays = len(self.played)
        tree.collapseItem(other)
        self.pump()
        self.assertFalse(other.isExpanded())
        self.assertEqual(len(self.played), plays)  # collapsing does not reload the clip
        tree.expandItem(other)
        self.pump()
        self.assertTrue(other.isExpanded())


if __name__ == "__main__":
    unittest.main()
