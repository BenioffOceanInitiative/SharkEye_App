"""Background experiment upload with its progress and summary dialogs.

The upload itself is ``sharkeye.services.upload.upload_batch`` (no Qt, no widgets);
``UploadJob`` runs it on a daemon thread and ``start_background_upload`` owns the dialogs."""
import os
import threading
from pathlib import Path

from PyQt6.QtWidgets import (QApplication, QVBoxLayout, QPushButton, QLabel, QMessageBox, QDialog)
from PyQt6.QtCore import pyqtSignal, QObject, Qt

from log_config import get_logger
from sharkeye.services.upload import UPLOAD_API_URL, upload_batch

# Same logger name as before the move, so log lines read exactly as they did.
logger = get_logger("sharkeye.app")


# Upload jobs still running; holds references so they outlive the dialog that
# started them, and lets closeEvent warn before quitting mid-upload.
_ACTIVE_UPLOAD_JOBS = set()


class UploadJob(QObject):
    """Uploads experiments one after another on a background (daemon) thread.

    A daemon thread rather than a QThread so quitting mid-upload cannot abort the
    process ("QThread destroyed while running"); the state file marks it for retry.
    The signals are emitted from that thread: connect them with QueuedConnection
    (start_background_upload does) so slots run on the GUI thread and may touch widgets."""
    status_changed = pyqtSignal(str)
    upload_finished = pyqtSignal(dict)  # {experiment_dir: (success, message)}

    def __init__(self, api_url, experiment_dirs, skip_if_unchanged=False):
        super().__init__()
        self.api_url = api_url
        self.experiment_dirs = [str(e) for e in experiment_dirs]
        self.skip_if_unchanged = skip_if_unchanged

    def start(self):
        threading.Thread(target=self._run, name="sharkeye-upload", daemon=True).start()

    def _run(self):
        results = upload_batch(self.api_url, self.experiment_dirs,
                               status_cb=self.status_changed.emit,
                               skip_if_unchanged=self.skip_if_unchanged)
        self.upload_finished.emit(results)


def start_background_upload(parent, experiment_dirs, api_url=UPLOAD_API_URL, skip_if_unchanged=False):
    """Upload experiments off the GUI thread with a non-modal progress window, then
    show one summary. Returns the UploadJob, or None if there was nothing to upload."""
    experiment_dirs = [str(e) for e in experiment_dirs if e and os.path.isdir(str(e))]
    if not experiment_dirs:
        return None
    n = len(experiment_dirs)
    dlg = QDialog(parent)
    dlg.setWindowTitle("Uploading to Cloud")
    dlg.setModal(False)
    layout = QVBoxLayout(dlg)
    layout.addWidget(QLabel(f"Uploading {n} experiment{'s' * (n > 1)} in the background. "
                            "You can keep working."))
    status_label = QLabel("Starting…")
    status_label.setWordWrap(True)
    layout.addWidget(status_label)
    hide_btn = QPushButton("Hide")
    hide_btn.clicked.connect(dlg.hide)
    layout.addWidget(hide_btn)
    dlg.show()

    job = UploadJob(api_url, experiment_dirs, skip_if_unchanged=skip_if_unchanged)
    _ACTIVE_UPLOAD_JOBS.add(job)

    def _on_status(msg):
        try:
            status_label.setText(msg)
        except RuntimeError:  # dialog's parent was closed; the upload carries on
            pass

    def _on_done(results):
        _ACTIVE_UPLOAD_JOBS.discard(job)
        try:
            dlg.close()
        except RuntimeError:
            pass
        failed = {exp: msg for exp, (ok, msg) in results.items() if not ok}
        box = QMessageBox(QApplication.activeWindow())
        if not failed:
            box.setWindowTitle("Upload Complete")
            box.setText(f"Uploaded {n} experiment{'s' * (n > 1)}.")
        else:
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Upload Error")
            box.setText(f"{len(failed)} of {n} upload(s) failed. They will be offered for retry "
                        "the next time SharkEye starts, or upload them again from "
                        "Settings → Cloud Features.\n\n"
                        + "\n".join(f"{Path(exp).name}: {msg}" for exp, msg in failed.items()))
        box.exec()

    job.status_changed.connect(_on_status, Qt.ConnectionType.QueuedConnection)
    job.upload_finished.connect(_on_done, Qt.ConnectionType.QueuedConnection)
    job.start()
    return job
