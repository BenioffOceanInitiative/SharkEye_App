"""Offscreen boot test: build the real MainWindow and visit every screen.

Home (queue a video) -> Settings (every page) -> History (Review Previous
Experiments, on a seeded experiment) -> Review (grouped list, a track selected) ->
Help (Report a Problem) -> Home. Catches a page that no longer builds, a renamed attribute a slot depends on,
or an exception in a navigation slot.

Runs offscreen with isolated QSettings and a temp results folder (tests/qt_isolation.py).
Model loading, the update check, the help-docs sync and the upload-retry prompt are
stubbed out (no network, no weights needed; --smoke-test and the golden test cover
the models). Skipped when PyQt6/torch/ultralytics are missing or Qt cannot start.
~5 s, mostly importing torch.
"""
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import qt_isolation  # noqa: E402

GOLDEN = HERE / "golden" / "example_footage"
VIDEO = ROOT / "sample_data" / "example_footage.mp4"
EXPERIMENT = "12232026_120000"


class AppBootTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ok, why = qt_isolation.qt_stack_available()
        if not ok:
            raise unittest.SkipTest(why)
        cls.app_mod, cls.tmp = qt_isolation.import_app()
        from PyQt6.QtWidgets import QApplication, QMessageBox

        cls.qapp = QApplication.instance() or QApplication([])
        cls.app_mod.apply_theme(cls.qapp)

        # One seeded experiment for History/Review: the golden CSV + best frame.
        results = Path(cls.app_mod.get_results_dir())
        exp = results / EXPERIMENT
        if exp.exists():
            shutil.rmtree(exp)
        for sub in ("detection_results", "frames"):
            shutil.copytree(GOLDEN / sub, exp / sub)
        cls._write_clip(exp / "frames" / "example_footage.mp4_1.jpg",
                        exp / "tracking_gifs" / "example_footage.mp4_1.mp4")
        cls.exp_dir = exp

        cls.dialogs = []
        mw = cls.app_mod.MainWindow
        cls._patches = [
            mock.patch.object(mw, "_start_model_loading", lambda self: None),
            mock.patch.object(mw, "check_for_update", lambda self: None),
            mock.patch.object(mw, "sync_help_docs", lambda self: None),
            mock.patch.object(mw, "_offer_pending_upload_retry", lambda self: None),
        ]
        for name, ret in (("information", QMessageBox.StandardButton.Ok),
                          ("warning", QMessageBox.StandardButton.Ok),
                          ("critical", QMessageBox.StandardButton.Ok),
                          ("question", QMessageBox.StandardButton.No)):
            def _stub(*a, _n=name, _r=ret, **k):
                cls.dialogs.append((_n, a[1] if len(a) > 1 else "", a[2] if len(a) > 2 else ""))
                return _r
            cls._patches.append(mock.patch.object(QMessageBox, name, staticmethod(_stub)))

        def _exec(box, *a, **k):
            cls.dialogs.append(("exec", box.windowTitle(), box.text()))
            return QMessageBox.StandardButton.Ok
        cls._patches.append(mock.patch.object(QMessageBox, "exec", _exec))
        for p in cls._patches:
            p.start()

        cls.window = mw()
        cls.window.resize(1280, 800)
        cls.window.show()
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

    @staticmethod
    def _write_clip(frame_path, clip_path, n=5):
        """A tiny mp4v clip (what tracking_gifs/ holds) made from the golden frame."""
        import cv2
        clip_path.parent.mkdir(parents=True, exist_ok=True)
        img = cv2.resize(cv2.imread(str(frame_path)), (320, 180))
        out = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
        for _ in range(n):
            out.write(img)
        out.release()

    @classmethod
    def pump(cls, n=5):
        for _ in range(n):
            cls.qapp.processEvents()

    def test_1_home(self):
        w = self.window
        self.assertIs(w.stack_widget.currentWidget(), w.home_widget)
        self.assertGreater(w.drone_select.count(), 0)
        self.assertGreaterEqual(w.drone_select.findText("Air 2S"), 0)
        if VIDEO.is_file():
            w.add_video_paths([str(VIDEO)])
            self.pump()
            self.assertEqual(w.video_list.rowCount(), 1)

    def test_2_every_settings_page(self):
        dlg = self.app_mod.SettingsDialog(self.window.settings_obj)
        dlg.show()
        self.pump()
        n = dlg.category_list.count()
        self.assertEqual(n, dlg.pages.count())
        self.assertEqual(n, 8)
        for i in range(n):
            dlg.category_list.setCurrentRow(i)
            self.pump()
            page = dlg.pages.currentWidget()
            with self.subTest(page=dlg.category_list.item(i).text()):
                self.assertEqual(dlg.pages.currentIndex(), i)
                self.assertTrue(page.isVisible())
                self.assertGreater(page.width(), 0)
        # The two experiment pages list the seeded experiment.
        for page in (dlg.historical_settings_page, dlg.cloud_feature_page):
            dlg.pages.setCurrentWidget(page)
            page.populate_experiment_table()
            self.pump()
        dlg.close()
        self.pump()
        # The real entry point (exec() is auto-rejected offscreen) and its follow-up code.
        self.window.load_drone_settings()
        self.pump()

    def test_3_history_and_review(self):
        w = self.window
        w.go_to_review_history()
        self.pump(20)
        self.assertIs(w.stack_widget.currentWidget(), w.review_widget)
        self.assertTrue(w.reviewing_history)
        self.assertGreaterEqual(w.review_dropdown.count(), 1)
        self.assertEqual(w.review_dropdown.currentData(), EXPERIMENT)
        # Grouped list: one video row with its one shark beneath it.
        tree = w.historical_items
        self.assertEqual(tree.topLevelItemCount(), 1)
        self.assertEqual(tree.track_count(), 1)
        video = tree.topLevelItem(0)
        self.assertTrue(video.text(0).startswith("example_footage.mp4"))
        self.assertTrue(video.isExpanded())
        # Select the video row: selects its first shark, which shows its clip and label.
        tree.setCurrentItem(video)
        self.pump(20)
        self.assertIs(tree.current_track(), video.child(0))
        self.assertEqual(w.review_page.current_detection_index, 0)

    def test_3b_shell_chrome(self):
        """2026-12-24: no Device label in the status bar, Report a Problem in Help."""
        from PyQt6.QtWidgets import QLabel
        w = self.window
        w._on_device_chosen("CPU", "test")
        self.pump()
        texts = [lbl.text() for lbl in w.statusBar().findChildren(QLabel)]
        self.assertFalse([t for t in texts if t.startswith("Device:")], texts)
        self.assertFalse([b for b in w.banner.findChildren(type(w.banner_help_button))
                          if "Report" in b.text()])
        opened = []
        with mock.patch.object(self.app_mod.ReportProblemDialog, "exec",
                               lambda dlg: opened.append(dlg.parent()) or 0):
            w.show_help_docs()
            self.pump()
            help_window = w._help_docs_window
            help_window.report_problem_button.click()
            self.pump()
            help_window.close()
        self.assertEqual(opened, [help_window])

    def test_4_back_home(self):
        w = self.window
        w.go_to_home()
        self.pump()
        self.assertIs(w.stack_widget.currentWidget(), w.home_widget)
        self.assertFalse(w.reviewing_history)

    def test_5_no_error_dialogs(self):
        errors = [d for d in self.dialogs if d[0] == "critical"]
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
