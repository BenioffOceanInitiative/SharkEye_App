"""Services off the GUI thread (refactor step 7), with fake HTTP: no network.

* sharkeye.services.updates: version check and help-docs sync (params, timeouts,
  path-traversal guard, version stamped only after every file lands).
* sharkeye.services.feedback: the report-a-problem POST.
* sharkeye.services.upload.upload_batch.
* sharkeye.ui.background (PyQt6 only, no widgets): BackgroundTask delivers on the GUI
  thread through a queued signal; retire_thread never waits past its bound.
* ReportProblemDialog sends on a background thread and keeps the GUI responsive.

The pure tests need only requests; the Qt ones skip like the boot test.
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import qt_isolation  # noqa: E402

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None


class FakeResponse:
    def __init__(self, payload=None, status=200, content=b""):
        self._payload = payload
        self.status_code = status
        self.content = content

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeHttp:
    """Records every call; answers GET by URL (a dict) and POST with ``post_response``."""

    def __init__(self, get_responses=None, post_response=None, raise_exc=None):
        self.get_responses = get_responses or {}
        self.post_response = post_response or FakeResponse()
        self.raise_exc = raise_exc
        self.calls = []
        self.threads = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(("GET", url, params, timeout))
        self.threads.append(threading.get_ident())
        if self.raise_exc:
            raise self.raise_exc
        return self.get_responses[url]

    def post(self, url, json=None, timeout=None):
        self.calls.append(("POST", url, json, timeout))
        self.threads.append(threading.get_ident())
        if self.raise_exc:
            raise self.raise_exc
        return self.post_response


@unittest.skipIf(requests is None, "requests not installed")
class UpdatesServiceTest(unittest.TestCase):
    URL = "https://example.invalid/sign-up"

    def setUp(self):
        from sharkeye.services import updates
        self.updates = updates

    def test_check_version(self):
        for up_to_date, want in ((True, False), (False, True)):
            http = FakeHttp({self.URL: FakeResponse(up_to_date)})
            self.assertIs(self.updates.check_version(self.URL, "macOS_Silicon", "abc", http=http), want)
            self.assertEqual(http.calls, [("GET", self.URL, {"request": "check_version",
                                                             "user_os": "macOS_Silicon",
                                                             "latest_commit": "abc"}, 10)])

    def test_check_version_errors_raise(self):
        with self.assertRaises(requests.HTTPError):
            self.updates.check_version(self.URL, "x", "y", http=FakeHttp({self.URL: FakeResponse(None, 500)}))
        with self.assertRaises(requests.ConnectionError):
            self.updates.check_version(self.URL, "x", "y",
                                       http=FakeHttp(raise_exc=requests.ConnectionError("down")))

    def _docs(self, tmp, version=3):
        (tmp / "images").mkdir()
        (tmp / "images" / "a.png").write_bytes(b"png")
        (tmp / "USER_GUIDE_VISUAL.md").write_text("old")
        (tmp / "docs_version.json").write_text(json.dumps({"doc_version": version}))

    def test_sync_up_to_date(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self._docs(tmp)
            http = FakeHttp({self.URL: FakeResponse({"up_to_date": True})})
            self.assertFalse(self.updates.sync_help_docs(self.URL, docs_dir=str(tmp), http=http))
            self.assertEqual(http.calls[0][2], {"request": "check_docs", "doc_version": 3})
            self.assertEqual(http.calls[0][3], 15)

    def test_sync_downloads_then_stamps(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self._docs(tmp)
            files = {"USER_GUIDE_VISUAL.md": "https://f/guide", "images/b.png": "https://f/b"}
            http = FakeHttp({self.URL: FakeResponse({"files": files, "doc_version": 4}),
                             "https://f/guide": FakeResponse(content=b"new guide"),
                             "https://f/b": FakeResponse(content=b"B")})
            self.assertTrue(self.updates.sync_help_docs(self.URL, docs_dir=str(tmp), http=http))
            self.assertEqual((tmp / "USER_GUIDE_VISUAL.md").read_bytes(), b"new guide")
            self.assertEqual((tmp / "images" / "b.png").read_bytes(), b"B")
            self.assertEqual(json.loads((tmp / "docs_version.json").read_text())["doc_version"], 4)
            self.assertEqual([c[3] for c in http.calls[1:]], [60, 60])

    def test_sync_missing_docs_requests_latest(self):
        with tempfile.TemporaryDirectory() as d:
            http = FakeHttp({self.URL: FakeResponse({"up_to_date": True})})
            self.updates.sync_help_docs(self.URL, docs_dir=d, http=http)
            self.assertEqual(http.calls[0][2], {"request": "request_latest"})

    def test_sync_rejects_traversal_and_keeps_version(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self._docs(tmp)
            http = FakeHttp({self.URL: FakeResponse({"files": {"../evil.md": "https://f/e"},
                                                     "doc_version": 9})})
            with self.assertRaises(ValueError):
                self.updates.sync_help_docs(self.URL, docs_dir=str(tmp), http=http)
            self.assertEqual(json.loads((tmp / "docs_version.json").read_text())["doc_version"], 3)

    def test_sync_failed_file_keeps_version(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self._docs(tmp)
            http = FakeHttp({self.URL: FakeResponse({"files": {"x.md": "https://f/x"}, "doc_version": 9}),
                             "https://f/x": FakeResponse(status=403)})
            with self.assertRaises(requests.HTTPError):
                self.updates.sync_help_docs(self.URL, docs_dir=str(tmp), http=http)
            self.assertEqual(json.loads((tmp / "docs_version.json").read_text())["doc_version"], 3)

    def test_sync_bad_shape(self):
        with tempfile.TemporaryDirectory() as d:
            for payload in ([1, 2], {"files": {}, "doc_version": 2}, {"files": {"a": "b"}}):
                with self.subTest(payload=payload), self.assertRaises(ValueError):
                    self.updates.sync_help_docs(self.URL, docs_dir=d,
                                                http=FakeHttp({self.URL: FakeResponse(payload)}))


@unittest.skipIf(requests is None, "requests not installed")
class FeedbackServiceTest(unittest.TestCase):
    def setUp(self):
        from sharkeye.services import feedback
        self.feedback = feedback

    def test_send_posts_payload(self):
        http = FakeHttp()
        with mock.patch.object(self.feedback, "get_commit_hash", return_value="c0ffee"), \
                mock.patch.object(self.feedback, "read_local_doc_version", return_value=7):
            payload = self.feedback.send_feedback("it broke", http=http)
        self.assertEqual(payload, {"name": "", "email": "", "feedback": "it broke",
                                   "commit_hash": "c0ffee", "help_docs_version": 7})
        self.assertEqual(http.calls, [("POST", self.feedback.FEEDBACK_ENDPOINT, payload, 30)])

    def test_send_raises_on_http_error(self):
        http = FakeHttp(post_response=FakeResponse(status=500))
        with mock.patch.object(self.feedback, "get_commit_hash", return_value=""):
            with self.assertRaises(requests.HTTPError):
                self.feedback.send_feedback("x", http=http)

    def test_no_endpoint_prints(self):
        http = FakeHttp()
        with mock.patch("builtins.print") as p:
            self.feedback.submit_feedback_payload({"feedback": "x"}, http=http, endpoint="")
        self.assertEqual(http.calls, [])
        p.assert_called_once()

    def test_report_problem_reexports(self):
        ok, why = qt_isolation.qt_stack_available()
        if not ok:
            self.skipTest(why)
        qt_isolation.import_app()  # settings/results isolated before any app import
        import report_problem
        for name in ("FEEDBACK_ENDPOINT", "FEEDBACK_MAX_CHARS", "build_feedback_payload",
                     "get_commit_hash", "submit_feedback_payload"):
            self.assertIs(getattr(report_problem, name), getattr(self.feedback, name))


class UploadBatchTest(unittest.TestCase):
    def test_runs_each_and_collects(self):
        try:
            from sharkeye.services.upload import upload_batch
        except ImportError as e:
            self.skipTest(f"upload deps missing: {e}")
        seen = []

        def fake_upload(api_url, exp, status_cb=None, skip_if_unchanged=False):
            seen.append((api_url, exp, skip_if_unchanged))
            status_cb(f"uploading {exp}")
            return (exp != "b", "ok" if exp != "b" else "HTTP 500")
        statuses = []
        res = upload_batch("U", ["a", "b"], status_cb=statuses.append, skip_if_unchanged=True,
                           upload=fake_upload)
        self.assertEqual(res, {"a": (True, "ok"), "b": (False, "HTTP 500")})
        self.assertEqual(seen, [("U", "a", True), ("U", "b", True)])
        self.assertEqual(statuses, ["uploading a", "uploading b"])


class QtBackgroundTest(unittest.TestCase):
    """BackgroundTask / retire_thread / the report dialog, on an offscreen QApplication."""

    @classmethod
    def setUpClass(cls):
        ok, why = qt_isolation.qt_stack_available()
        if not ok:
            raise unittest.SkipTest(why)
        cls.app, cls.tmp = qt_isolation.import_app()
        from PyQt6.QtWidgets import QApplication
        cls.qapp = QApplication.instance() or QApplication([])

    def _spin(self, cond, timeout=10.0):
        end = time.monotonic() + timeout
        while not cond() and time.monotonic() < end:
            self.qapp.processEvents()
            time.sleep(0.01)
        return cond()

    def test_task_delivers_on_gui_thread(self):
        from sharkeye.ui.background import BackgroundTask, _ACTIVE_TASKS
        gui = threading.get_ident()
        ran_on, got = [], []

        def work():
            ran_on.append(threading.get_ident())
            return 42
        BackgroundTask(work).start(lambda r: got.append((r, threading.get_ident())))
        self.assertTrue(self._spin(lambda: got))
        self.assertEqual(got, [(42, gui)])
        self.assertNotEqual(ran_on, [gui])
        self.assertTrue(self._spin(lambda: not _ACTIVE_TASKS))

    def test_task_reports_failure(self):
        from sharkeye.ui.background import BackgroundTask

        def boom():
            raise RuntimeError("no network")
        errs, oks = [], []
        BackgroundTask(boom).start(oks.append, errs.append)
        self.assertTrue(self._spin(lambda: errs))
        self.assertEqual((oks, errs), ([], ["no network"]))

    def test_retire_thread_is_bounded(self):
        from PyQt6.QtCore import QThread
        from sharkeye.ui.background import retire_thread, _RETIRED_THREADS
        release = threading.Event()

        class Stuck(QThread):
            def run(self):
                release.wait(20)
        t = Stuck()
        t.start()
        t0 = time.monotonic()
        self.assertFalse(retire_thread(t, timeout_ms=200))
        self.assertLess(time.monotonic() - t0, 5)
        self.assertTrue(any(e[0] is t for e in _RETIRED_THREADS))
        release.set()
        self.assertTrue(self._spin(lambda: not any(e[0] is t for e in _RETIRED_THREADS)))

        idle = QThread()
        idle.start()
        self.assertTrue(retire_thread(idle, timeout_ms=5000))

    def test_report_dialog_sends_off_the_gui_thread(self):
        import report_problem
        gui = threading.get_ident()
        posted_on, release = [], threading.Event()

        def slow_send(text):
            posted_on.append(threading.get_ident())
            release.wait(10)
            return {"commit_hash": "c", "help_docs_version": 1, "feedback": text}
        box = mock.MagicMock()
        with mock.patch.object(report_problem, "send_feedback", slow_send), \
                mock.patch.object(report_problem, "QMessageBox", box):
            dlg = report_problem.ReportProblemDialog()
            dlg.show()
            dlg.feedback_edit.setPlainText("broken")
            dlg.share_button.click()          # returns at once: the POST is on a thread
            self.assertTrue(self._spin(lambda: posted_on))
            self.assertNotEqual(posted_on[0], gui)
            self.assertFalse(dlg.share_button.isEnabled())
            dlg.feedback_edit.setPlainText("broken again")   # still disabled while sending
            self.assertFalse(dlg.share_button.isEnabled())
            release.set()
            self.assertTrue(self._spin(lambda: box.information.called))
            self.assertEqual(dlg.result(), dlg.DialogCode.Accepted)

    def test_report_dialog_failure_reenables(self):
        import report_problem

        def failing_send(text):
            raise requests.ConnectionError("offline")
        box = mock.MagicMock()
        with mock.patch.object(report_problem, "send_feedback", failing_send), \
                mock.patch.object(report_problem, "QMessageBox", box):
            dlg = report_problem.ReportProblemDialog()
            dlg.show()
            dlg.feedback_edit.setPlainText("broken")
            dlg.share_button.click()
            self.assertTrue(self._spin(lambda: box.critical.called))
            self.assertIn("offline", box.critical.call_args[0][2])
            self.assertTrue(dlg.share_button.isEnabled())
            dlg.close()

    def test_update_check_and_docs_sync_run_off_the_gui_thread(self):
        """MainWindow.check_for_update / sync_help_docs on a stand-in window: the HTTP
        runs on another thread, the result slot on the GUI thread."""
        from types import SimpleNamespace
        mw = self.app.MainWindow
        gui = threading.get_ident()
        calls, http_threads = [], []

        def fake_check(endpoint, os_key, commit):
            http_threads.append(threading.get_ident())
            return True
        def fake_sync(endpoint):
            http_threads.append(threading.get_ident())
            raise requests.ConnectionError("offline")
        win = SimpleNamespace(
            settings_obj=SimpleNamespace(ignore_update=False),
            on_version_check_finished=lambda *a: calls.append(("version", a, threading.get_ident())),
            on_docs_sync_finished=lambda *a: calls.append(("docs", a, threading.get_ident())))
        with mock.patch.object(self.app, "get_build_info",
                               return_value={"os": "macOS_Silicon", "commit": "abc"}), \
                mock.patch.object(self.app, "check_version", fake_check), \
                mock.patch.object(self.app, "_sync_help_docs", fake_sync):
            mw.check_for_update(win)
            mw.sync_help_docs(win)
            self.assertTrue(self._spin(lambda: len(calls) == 2))
        self.assertNotIn(gui, http_threads)
        self.assertEqual(sorted(calls), [("docs", (False, "offline"), gui),
                                         ("version", (True, "macOS_Silicon", ""), gui)])

    def test_no_update_thread_classes_left(self):
        # The version check and docs sync now run as BackgroundTasks (daemon threads).
        self.assertFalse(hasattr(self.app, "VersionCheckThread"))
        self.assertFalse(hasattr(self.app, "DocsSyncThread"))


if __name__ == "__main__":
    unittest.main()
