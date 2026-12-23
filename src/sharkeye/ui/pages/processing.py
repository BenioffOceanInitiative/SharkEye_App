"""Processing: one batch run, from Process Videos to the review screen (refactor step 8).

``ProcessingController`` owns the run state (queue, worker thread, post-process pool,
cancel) and the ``ProgressDialog``. It is a QObject, not a page: the run shows in a
non-modal dialog over Home. The window gives it the worker classes it starts
(``ProcessingServices``), so this module does not import ``sharkeye_app``.
"""
import os
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
from PyQt6.QtCore import QDateTime, QObject, Qt, QThread, QThreadPool, QTimer
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel, QMessageBox,
                             QProgressBar, QPushButton, QSizePolicy, QVBoxLayout)

import utility
from log_config import get_logger
from segmentation.segmentation_model import release_sam_model
from tutorial import count_tracks_in_experiment_dir, sample_results_path

from sharkeye.formatting import _csv_value_is_empty, _strip_status_emoji, format_time
from sharkeye.storage.experiment import (ExperimentStore, _remove_partial_video_outputs,
                                         default_experiment_note)
from sharkeye.ui.background import retire_thread
from sharkeye.ui.pages.home import ADD_DRONE_SENTINEL

logger = get_logger("sharkeye.app")


def experiment_store():
    """An ExperimentStore over the current results folder (resolved on each call)."""
    return ExperimentStore(utility.get_results_dir())


@dataclass
class ProcessingServices:
    """What a run starts, supplied by the window (defined in sharkeye_app)."""
    worker_cls: Any            # VideoProcessingWorker(video_path, model, output_dir, ...)
    job_cls: Any               # PostProcessJob(payload, output_dir, video_name, ...)
    signals_cls: Any           # PostProcessSignals(parent)
    annotation_settings: Callable  # settings -> (color, box px, text px, text scale)


class ProcessingController(QObject):
    """Runs the queued videos one at a time and reports to the window.

    API used by the shell and the other pages: ``toggle_processing`` (Process /
    Cancel), ``is_processing``, ``tracks`` / ``video_queue`` / ``current_output_dir``
    (the finished run), ``reset_run`` (back to Home) and ``shutdown`` (window close).
    """

    def __init__(self, win, services):
        super().__init__()
        self.win = win
        self.services = services
        self._init_processing_state()

    def _init_processing_state(self):
        self.is_processing = False
        self.timer = QTimer(self.win)
        self.timer.timeout.connect(self.update_timer)
        self.start_time = None
        self.elapsed_time = 0
        self.current_video = ""
        self.tracks = {}
        self.video_queue = []
        self.current_video_index = 0
        self.total_videos = 0
        self.processed_videos = 0
        self.processing_thread = None
        self.processing_worker = None
        # Background pool for per-video post-processing (training-frame export + GIF
        # encoding); capped at 1 so it doesn't starve inference.
        self.postproc_pool = QThreadPool(self.win)
        self.postproc_pool.setMaxThreadCount(1)
        # Segmentation / post-processing progress (see PostProcessJob._emit).
        self._postproc_signals = self.services.signals_cls(self.win)
        # Emitted from the post-process pool's threads.
        self._postproc_signals.progress.connect(self.on_postproc_progress,
                                                Qt.ConnectionType.QueuedConnection)
        self._seg_latest = None          # newest progress dict not yet shown
        self._seg_apply_pending = False  # a throttled apply is scheduled
        self._seg_last_apply = 0.0
        self._awaiting_first_frame = False
        self.batch_timings = []  # per-video phase timings for the batch summary
        self.failed_videos = []  # [(video_filename, message)] for videos whose worker crashed
        self._worker_active = False  # a worker is mid-video and will emit exactly one result signal
        self._cancel_requested = False  # cooperative cancel in progress ("Stopping…")
        self._cancel_keep_finished = False
        self.progress_status = None  # string summarizing current process (Running Inference, Uploading Frames, etc.)

    def set_progress_status(self, status: str):
        """Update progress_status and the progress status label when present."""
        self.progress_status = status if status else None
        if getattr(self, "progress_status_label", None) is not None:
            self.progress_status_label.setText(self._progress_status_text(status))

    def _progress_status_text(self, status):
        """Prefix the status with which video is running ("Video 2 of 5 · name"), so a
        batch run says where it is (audit A5)."""
        queue = getattr(self, "video_queue", None) or []
        index = getattr(self, "current_video_index", 0)
        if not status or not getattr(self, "is_processing", False) or not 0 <= index < len(queue):
            return status or ""
        name = os.path.basename(queue[index])
        return f"Video {index + 1} of {len(queue)} · {name} — {status}"

    def toggle_processing(self):
        if not self.win.home_page.flight_location_input.text():
            QMessageBox.warning(self.win, "Failed to Start Processing", "Please enter the flight location for the selected videos")
            return
        if not self.win.home_page.altitude_input.text():
            QMessageBox.warning(self.win, "Failed to Start Processing", "Please enter the flight altitude for the selected videos")
            return
        if self.win.home_page.drone_select.currentData(Qt.ItemDataRole.UserRole) == ADD_DRONE_SENTINEL:
            QMessageBox.warning(self.win, "Failed to Start Processing", "Please select a drone model for the selected videos")
            return
        if not self.is_processing:
            if not self.win.model_ready:
                # Background model load (or weight download) hasn't finished; auto-start
                # once it does. Restart the loader if an earlier attempt failed.
                self.win._pending_start = True
                self.win.home_page.process_button.setEnabled(False)
                self.win.home_page.process_button.setText(self.win.statusBar().currentMessage()
                                            if self.win._model_loading and self.win.statusBar().currentMessage()
                                            else "Loading model…")
                self.win._start_model_loading()
                return
            self.start_processing()
        else:
            self.confirm_cancel_processing()
        
    def create_progress_dialog(self):
        """Create a non-modal dialog that displays the frame, progress bar, and timer."""
        # Close existing dialog if present
        if getattr(self, "progress_display_dialog", None):
            try:
                self.progress_display_dialog.close()
            except Exception:
                pass

        dlg = ProgressDialog(self.win, self.progress_status, on_cancel=self.toggle_processing,
                             is_running=lambda: self.is_processing,
                             on_close_while_running=self.confirm_cancel_processing)
        self.frame_display = dlg.frame_display
        self.progress_bar = dlg.progress_bar
        self.progress_status_label = dlg.progress_status_label
        self.timer_label = dlg.timer_label
        self.progress_info = dlg.progress_info
        self.cancel_processsing_button = dlg.cancel_button

        self.frame_display.show()
        self.progress_bar.show()
        self.progress_status_label.show()
        self.timer_label.show()
        
        self.progress_bar.setValue(0)
        self.start_time = QDateTime.currentDateTime()
        self.timer.start(1000)
        self.elapsed_time = 0
        self.update_timer()
        self.set_progress_status("Running Inference")

        # Disable Homescreen Buttons While Processing
        self.progress_display_dialog = dlg
        self.progress_display_dialog.show()

    def start_processing(self):
        self.is_processing = True
        # Invalidate any review wait left over from a cancelled run.
        self._review_wait_seq = getattr(self, "_review_wait_seq", 0) + 1
        self.batch_timings = []
        self._seg_latest = None
        self.failed_videos = []
        self._cancel_requested = False
        self.win.home_page.remove_all_button.setEnabled(False)
        self.win.home_page.set_inputs_enabled(False)
        self.win.home_page.process_button.setEnabled(False)

        self.create_progress_dialog()

        # Reset processing state
        self.tracks = {}
        self.current_video_index = 0
        self.processed_videos = 0
        self.total_videos = len(self.video_queue)
        
        # Reset any prefixed emojis
        for i in range(self.win.home_page.video_list.rowCount()): 
            item = self.win.home_page.video_list.item(i, 0)
            item.setText(item.text().replace('🔎 ', '').replace('✅ ', ''))

        # Save last flight location and last selected drone model
        self.win.settings_obj.last_flight_location = self.win.home_page.flight_location_input.text()
        self.win.settings_obj.last_drone_type = self.win.home_page.drone_select.currentText()

        self.video_queue = self.win.home_page.queued_video_paths()
        self.current_video_index = 0
        self.total_videos = len(self.video_queue)
        self.processed_videos = 0
        
        timestamp = datetime.now().strftime("%m%d%Y_%H%M%S")
        store = experiment_store()
        self.current_output_dir = str(store.experiment_dir(timestamp))
        os.makedirs(self.current_output_dir, exist_ok=True)
        video_names = [os.path.basename(v) for v in self.video_queue]
        store.write_note(timestamp, default_experiment_note(video_names))
        
        # Validate resolution before processing
        if self.video_queue:
            valid_resolutions = self.win.home_page.get_valid_resolutions_for_drone(self.win.home_page.drone_select.currentText())
            open_errors = []
            resolution_mismatches = []

            for video_path in self.video_queue:
                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    open_errors.append(video_path)
                    continue

                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()

                if (width, height) not in valid_resolutions:
                    resolution_mismatches.append((os.path.basename(video_path), width, height))

            if open_errors:
                QMessageBox.critical(
                    self.win,
                    "Video Error",
                    "Could not open video(s):\n" + "\n".join(os.path.basename(v) for v in open_errors),
                )
                return

            if resolution_mismatches:
                mismatch_lines = "\n".join(f"{name}: {w}x{h}" for name, w, h in resolution_mismatches)
                QMessageBox.warning(
                    self.win,
                    "Resolution Mismatch",
                    f"The following video(s) have resolutions not valid for the selected drone:\n\n"
                    f"{mismatch_lines}\n\n"
                    f"Valid resolutions for '{self.win.home_page.drone_select.currentText()}':\n"
                    + "\n".join([f"{w}x{h}" for w, h in valid_resolutions]),
                )
                self.cancel_processing()
                return
    
        self.process_next_video()

    def process_next_video(self):
        if self.current_video_index < len(self.video_queue):
            self.process_video(self.video_queue[self.current_video_index])
        else:
            self.finish_processing()

    def process_video(self, video_path):
        self.current_video = video_path
        logger.info(f"[{self.current_video_index + 1}/{self.total_videos}] Processing {os.path.basename(video_path)}")

        # Reset all video list items to remove any existing emojis
        failed_names = {name for name, _msg in self.failed_videos}
        for i in range(self.win.home_page.video_list.rowCount()):
            item = self.win.home_page.video_list.item(i, 0)
            clean_text = _strip_status_emoji(item.text())
            path = item.data(Qt.ItemDataRole.UserRole)
            if path == video_path:
                item.setText(f"🔎 {clean_text}")  # Current video gets magnifying glass
            elif path in [self.video_queue[j] for j in range(self.current_video_index)]:
                if os.path.basename(path) in failed_names:
                    item.setText(f"❌ {clean_text}")  # Crashed videos get a cross, not a checkmark
                else:
                    item.setText(f"✅ {clean_text}")  # Completed videos get checkmark
            else:
                item.setText(clean_text)  # Pending videos have no emoji
        
        self.cleanup_previous_processing()
        
        self.processing_thread = QThread()
        self.processing_worker = self.services.worker_cls(video_path, self.win.model, self.current_output_dir, drone_type=self.win.home_page.drone_select.currentText(), altitude=float(self.win.home_page.altitude_input.text()), flight_location=self.win.home_page.flight_location_input.text())
        self.processing_worker.moveToThread(self.processing_thread)

        self.connect_worker_signals()
        
        self._worker_active = True
        self.processing_thread.start()

        self.update_video_list_emoji()
        self.prepare_frame_display()

        # Show an indeterminate (busy) bar until this video's first frame arrives.
        # This covers the model-warmup / video-open gap where the timer was running
        # but no frame had been displayed yet.
        self._awaiting_first_frame = True
        if getattr(self, "progress_bar", None) is not None:
            self.progress_bar.setRange(0, 0)

        self.false_positives_dir = os.path.join(self.current_output_dir, 'false_positives')

        os.makedirs(os.path.join(self.current_output_dir, 'frames'), exist_ok=True)
        os.makedirs(self.false_positives_dir, exist_ok=True)

    def _retire_processing_thread(self):
        """Stop the (idle) processing thread with a bounded wait; the worker's run() has
        already returned when this is called."""
        if self.processing_thread:
            retire_thread(self.processing_thread, self.processing_worker)
            self.processing_thread = None

    def cleanup_previous_processing(self):
        self._retire_processing_thread()
        if self.processing_worker:
            self.processing_worker.deleteLater()
            self.processing_worker = None

    def connect_worker_signals(self):
        self.processing_worker.frame_processed.connect(self.update_frame_display, Qt.ConnectionType.QueuedConnection)
        self.processing_worker.progress_update.connect(self.update_progress, Qt.ConnectionType.QueuedConnection)
        self.processing_worker.processing_complete.connect(self.processing_complete, Qt.ConnectionType.QueuedConnection)
        self.processing_worker.processing_failed.connect(self.on_video_failed, Qt.ConnectionType.QueuedConnection)
        self.processing_worker.processing_cancelled.connect(self.on_video_cancelled, Qt.ConnectionType.QueuedConnection)
        self.processing_worker.progress_status_changed.connect(self.set_progress_status, Qt.ConnectionType.QueuedConnection)
        self.processing_worker.postproc_ready.connect(self.dispatch_postproc_job, Qt.ConnectionType.QueuedConnection)
        self.processing_worker.video_timing_ready.connect(self.record_video_timing, Qt.ConnectionType.QueuedConnection)
        self.processing_thread.started.connect(self.processing_worker.run)

    def record_video_timing(self, timing):
        """Accumulate per-video phase timings for the end-of-batch summary."""
        self.batch_timings.append(timing)

    def dispatch_postproc_job(self, payload, output_dir, video_name, seg_ctx=None):
        """Queue per-video post-processing (SAM + CSV + export + clips) on the background
        pool so the next video can start inference."""
        if not payload and seg_ctx is None:
            return
        annotation_color, box_thickness, text_thickness, text_scale = self.services.annotation_settings(self.win.settings_obj)
        names = [os.path.basename(v) for v in (self.video_queue or [])]
        video_index = names.index(video_name) + 1 if video_name in names else self.current_video_index + 1
        job = self.services.job_cls(payload, output_dir, video_name, annotation_color,
                             box_thickness, text_thickness, text_scale, seg_ctx=seg_ctx,
                             progress_signals=self._postproc_signals,
                             video_index=video_index, video_count=max(len(names), video_index))
        self.postproc_pool.start(job)

    SEG_PROGRESS_MIN_INTERVAL = 0.1  # s; at most ~10 preview updates a second

    def on_postproc_progress(self, info):
        """Queued from PostProcessJob. Keeps only the newest update; shows it when no
        detection is running (the detection preview has priority), throttled."""
        if not self.is_processing or self._cancel_requested:
            return
        is_done = info.get('phase') == 'done'
        self._seg_latest = None if is_done else info
        if is_done:
            # Jobs run one at a time in queue order, so the last video's 'done' is the end.
            last = info.get('video_index') == info.get('video_count')
            if not last or self._worker_active:
                return
            # Last job finished: show a full bar while the review screen is built.
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(100)
            self.set_progress_status("Opening review…")
            return
        if self._worker_active or self._seg_apply_pending or self._seg_latest is None:
            return
        wait = self.SEG_PROGRESS_MIN_INTERVAL - (time.monotonic() - self._seg_last_apply)
        self._seg_apply_pending = True
        QTimer.singleShot(max(0, int(wait * 1000)), self._apply_seg_progress)

    def _apply_seg_progress(self):
        self._seg_apply_pending = False
        info = self._seg_latest
        if (info is None or not self.is_processing or self._cancel_requested
                or self._worker_active):
            return
        self._seg_last_apply = time.monotonic()
        image = info.get('image')
        if image is not None and not image.isNull():
            self.update_frame_display(image)
        total = max(1, int(info.get('total') or 1))
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(min(total, int(info.get('step') or 0)))
        self.set_progress_status(info.get('text') or "Finalizing")

    def update_video_list_emoji(self):
        for i in range(self.win.home_page.video_list.rowCount()):
            item = self.win.home_page.video_list.item(i, 0)
            if item.data(Qt.ItemDataRole.UserRole) == self.current_video:
                item.setText(f"🔎 {_strip_status_emoji(item.text())}")
                break

    def prepare_frame_display(self):
        self.frame_display.clear()
        self.frame_display.show()

    def confirm_cancel_processing(self):
        if self._cancel_requested:
            return  # already stopping; the result arrives via the worker's signal
        finished = len(self.tracks)  # videos whose results (CSV, images) are already on disk
        msg_box = QMessageBox(self.win)
        msg_box.setIcon(QMessageBox.Icon.NoIcon)
        msg_box.setWindowTitle("Confirm Cancellation")
        if finished > 0:
            msg_box.setText(
                f"Stop processing?\n\n{finished} video(s) have already finished. "
                "Keep their results, or discard the whole run?")
            keep_btn = msg_box.addButton(f"Keep {finished} finished", QMessageBox.ButtonRole.AcceptRole)
            discard_btn = msg_box.addButton("Discard all", QMessageBox.ButtonRole.DestructiveRole)
            continue_btn = msg_box.addButton("Continue processing", QMessageBox.ButtonRole.RejectRole)
            msg_box.setDefaultButton(continue_btn)
            msg_box.exec()
            clicked = msg_box.clickedButton()
            if clicked is keep_btn:
                self.cancel_processing(keep_finished=True)
            elif clicked is discard_btn:
                self.cancel_processing(keep_finished=False)
            return

        msg_box.setText("Are you sure you want to cancel?")
        msg_box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        msg_box.setDefaultButton(QMessageBox.StandardButton.No)

        if msg_box.exec() == QMessageBox.StandardButton.Yes:
            self.cancel_processing()

    def cancel_processing(self, keep_finished=False):
        """Cooperative cancel. Never terminate()s the worker thread: killing a thread
        inside torch/SAM can crash the app or corrupt state. The worker checks for
        interruption every frame and between SAM tracks and then emits
        processing_cancelled (or complete/failed if it was just finishing); the
        teardown happens in _finish_cancel when that signal arrives."""
        if self._cancel_requested:
            return
        self._cancel_requested = True
        self._cancel_keep_finished = keep_finished

        if not (self._worker_active and self.processing_thread and self.processing_worker):
            # Nothing running (e.g. cancelled before the first video started).
            self._finish_cancel()
            return

        # Stop the preview and progress updates; keep the result signals connected.
        for sig in (self.processing_worker.frame_processed,
                    self.processing_worker.progress_update,
                    self.processing_worker.progress_status_changed):
            try:
                sig.disconnect()
            except (TypeError, RuntimeError):
                pass
        if getattr(self, "cancel_processsing_button", None) is not None:
            self.cancel_processsing_button.setEnabled(False)
            self.cancel_processsing_button.setText("Stopping…")
        self.set_progress_status("Stopping… (finishing the current step)")
        logger.info("Cancel requested; waiting for the worker to stop at the next checkpoint")
        self.processing_thread.requestInterruption()

    def on_video_cancelled(self, video_filename):
        self._worker_active = False
        logger.info(f"Worker stopped on {video_filename}")
        if self._cancel_requested:
            self._finish_cancel()

    def on_video_failed(self, video_filename, message):
        self._worker_active = False
        if self._cancel_requested:
            self._finish_cancel()
            return
        logger.error(f"Video failed: {video_filename}: {message}")
        self.failed_videos.append((video_filename, message))
        for i in range(self.win.home_page.video_list.rowCount()):
            item = self.win.home_page.video_list.item(i, 0)
            if item.data(Qt.ItemDataRole.UserRole) == self.current_video:
                item.setText(f"❌ {_strip_status_emoji(item.text())}")
                break
        self._advance_after_video()

    def _finish_cancel(self):
        """Tear down after the worker has stopped (or when none was running)."""
        self._worker_active = False
        # The worker's run() has returned, so this only stops the idle event loop.
        self._retire_processing_thread()
        if self.processing_worker:
            self.processing_worker.deleteLater()
            self.processing_worker = None

        release_sam_model()
        self.is_processing = False
        self.progress_display_dialog.close()
        if getattr(self, "cancel_processsing_button", None) is not None:
            self.cancel_processsing_button.setEnabled(True)
            self.cancel_processsing_button.setText("Cancel Processing")

        # Reset button states
        self.win.home_page.set_inputs_enabled(True)
        self.win.home_page.update_remove_buttons()  # re-derives Remove All / Process from the list

        self.progress_bar.hide()
        self.timer_label.hide()
        self.progress_status_label.hide()
        self.timer.stop()
        self.frame_display.hide()
        self.set_progress_status("")

        # Reset video list items to clean state (no emojis)
        for i in range(self.win.home_page.video_list.rowCount()):
            item = self.win.home_page.video_list.item(i, 0)
            item.setText(_strip_status_emoji(item.text()))

        finished = len(self.tracks)
        keep = self._cancel_keep_finished and finished > 0
        out_dir = getattr(self, "current_output_dir", None)
        stopped_video = None
        if self.current_video and os.path.basename(self.current_video) not in self.tracks:
            stopped_video = os.path.basename(self.current_video)

        # Reset processing state
        self.current_video_index = 0
        self.processed_videos = 0
        self.tracks = {}
        self._cancel_requested = False
        self._cancel_keep_finished = False

        # Background exports (clips, shark_frames/) may still be writing into the
        # run folder: clean up only once the pool is idle, without blocking the GUI.
        if out_dir:
            self._cleanup_cancelled_output(out_dir, keep, stopped_video, finished)
        logger.info("Processing cancelled (%s)", f"kept {finished} finished video(s)" if keep else "discarded")

    def _cleanup_cancelled_output(self, out_dir, keep, stopped_video, finished, _tries=0):
        if not self.postproc_pool.waitForDone(0) and _tries < 3000:  # poll up to ~10 min
            QTimer.singleShot(200, lambda: self._cleanup_cancelled_output(
                out_dir, keep, stopped_video, finished, _tries + 1))
            return
        if not os.path.isdir(out_dir):
            return
        if not keep:
            try:
                shutil.rmtree(out_dir)
            except Exception as e:
                logger.error(f"Could not delete cancelled run folder {out_dir}: {e}")
            return
        if stopped_video:
            _remove_partial_video_outputs(out_dir, stopped_video)
        QMessageBox.information(
            self.win, "Processing Stopped",
            f"Kept the results of {finished} finished video(s) in:\n{out_dir}\n\n"
            "Open them from Review → Previous Experiments.")

    def update_progress(self, value):
        # Adjust progress calculation to account for post-processing
        video_progress = value * 0.9  # Assume video processing is 90% of total work
        post_processing_progress = 10 if self.processed_videos == self.total_videos else 0
        overall_progress = int((self.processed_videos * 100 + video_progress + post_processing_progress) / self.total_videos)
        self.progress_bar.setValue(overall_progress)

    def processing_complete(self, tracks, video_filename):
        self._worker_active = False
        self.tracks[video_filename] = tracks
        if self._cancel_requested:
            # The video finished just as Cancel was pressed: it counts as finished.
            self._finish_cancel()
            return
        self._advance_after_video()

    def _advance_after_video(self):
        self.win.current_detection_index = 0
        
        # Move to the next video
        self.processed_videos += 1
        self.current_video_index += 1

        if self.current_video_index < len(self.video_queue):
            self.process_video(self.video_queue[self.current_video_index])
        else:
            # Let the last video's background post-processing (SAM, CSV, clips) finish
            # writing to disk before building the review page (which loads them).
            # Polled, not waitForDone(): blocking here froze the GUI for the whole of
            # the last video's segmentation and export.
            self.set_progress_status("Finalizing")
            if self._seg_latest is not None and not self._seg_apply_pending:
                self._apply_seg_progress()
            self._review_wait_seq = getattr(self, "_review_wait_seq", 0) + 1
            self._show_review_when_postproc_idle(self._review_wait_seq)

    def _show_review_when_postproc_idle(self, seq):
        # A cancel (or a new run) since this wait began supersedes it.
        if seq != getattr(self, "_review_wait_seq", 0) or not self.is_processing:
            return
        if not self.postproc_pool.waitForDone(0):
            QTimer.singleShot(100, lambda: self._show_review_when_postproc_idle(seq))
            return
        if True:  # (kept indented as the old else-branch body)
            # Tutorial with no detections: install bundled sample_results so the
            # walkthrough still has a reviewable track (and the complete popup
            # reports that count).
            if getattr(self.win, "_guided_tour", None) is not None:
                self._seed_tutorial_sample_results_if_needed()
            # Sort tracks before showing review widget
            self.win.sort_tracks()
            # Update detection list
            self.win.update_detection_list()
            # Show first detection if available
            self.finish_processing()
            # Automatically show review widget after processing
            self.win.stack_widget.setCurrentWidget(self.win.review_widget)
            self.win.confirming_detections = True
            self.win.reviewing_history = False
            self.win.toggle_banner_buttons()
            self.win.switch_detection_list(show_historical=True)
            self.win.setup_review_dropdown(
                select_experiment=os.path.basename(self.current_output_dir)
            )
            self.win.edit_mode = False
            self.win.render_historical_experiments()
            self.win._enable_review_frame_controls()
            if tour := getattr(self.win, "_guided_tour", None):
                tour.on_review_ui_ready()

    def _tutorial_live_result_count(self) -> int:
        """Tracks found this run (in-memory, else CSV rows under current_output_dir)."""
        in_memory = sum(len(tracks) for tracks in getattr(self, "tracks", {}).values())
        if in_memory > 0:
            return in_memory
        out = getattr(self, "current_output_dir", None)
        if out and os.path.isdir(out):
            return count_tracks_in_experiment_dir(out)
        return 0

    def _seed_tutorial_sample_results_if_needed(self) -> bool:
        """Copy ``sample_data/sample_results`` into the run folder when the tour got 0 hits.

        Returns True when sample results were installed.
        """
        if self._tutorial_live_result_count() > 0:
            return False
        src = sample_results_path()
        if not src:
            logger.warning(
                "Tutorial produced 0 detections and sample_data/sample_results is missing"
            )
            return False
        dest = getattr(self, "current_output_dir", None)
        if not dest:
            return False
        try:
            os.makedirs(dest, exist_ok=True)
            for name in os.listdir(src):
                s_path = os.path.join(src, name)
                d_path = os.path.join(dest, name)
                if os.path.isdir(s_path):
                    if os.path.isdir(d_path):
                        shutil.rmtree(d_path)
                    shutil.copytree(s_path, d_path)
                else:
                    shutil.copy2(s_path, d_path)
            self._load_tracks_from_experiment_dir(dest)
            seeded = self._tutorial_live_result_count()
            logger.info(
                f"Tutorial seeded {seeded} track(s) from sample_results into {dest}"
            )
            return seeded > 0
        except Exception as e:
            logger.error(f"Failed to seed tutorial sample results: {e}")
            return False

    def _load_tracks_from_experiment_dir(self, experiment_dir):
        """Rebuild ``self.tracks`` from detection_results CSVs (enough for sort/count)."""
        store, experiment = ExperimentStore.for_dir(experiment_dir)
        loaded = {}
        if not store.detection_dir(experiment).is_dir():
            self.tracks = {}
            return
        for csv_path in store.list_detection_csvs(experiment):
            try:
                df = store.read_csv(csv_path)
            except Exception as e:
                logger.error(f"Error reading sample CSV {csv_path}: {e}")
                continue
            video_tracks = {}
            video_key = csv_path.name[:-4] if csv_path.name.lower().endswith(".csv") else csv_path.stem
            for _, row in df.iterrows():
                try:
                    tid = int(row.get("Track Id"))
                except (TypeError, ValueError):
                    continue
                video_name = str(row.get("video_name", video_key) or video_key)
                full_video = video_name
                for queued in getattr(self, "video_queue", []) or []:
                    if Path(queued).name == Path(video_name).name:
                        full_video = queued
                        break
                video_key = Path(full_video).name
                try:
                    longest_conf = float(row.get("Highest Confidence", 0) or 0)
                except (TypeError, ValueError):
                    longest_conf = 0.0
                length_raw = row.get("Length (ft)", "")
                try:
                    longest_length = (
                        float(length_raw) if not _csv_value_is_empty(length_raw) else 0.0
                    )
                except (TypeError, ValueError):
                    longest_length = 0.0
                video_tracks[tid] = {
                    "id": tid,
                    "unique_id": tid,
                    "timestamps": [0],
                    "video_name": full_video,
                    "longest_timestamp": 0,
                    "longest_conf": longest_conf,
                    "longest_length": longest_length,
                    "label": row.get("Label", "Shark") or "Shark",
                }
            if video_tracks:
                loaded[video_key] = video_tracks
        self.tracks = loaded

    def finish_processing(self):
        release_sam_model()
        self.is_processing = False
        self.timer.stop()
        self.win.home_page.process_button.setEnabled(True)  # Re-enable the process button
        
        # Calculate total time using the standalone function
        time_str = format_time(self.elapsed_time)

        # Calculate total detections (includes tutorial sample_results seed when used)
        total_detections = sum(len(tracks) for tracks in self.tracks.values())
        if total_detections == 0 and getattr(self, "current_output_dir", None):
            total_detections = count_tracks_in_experiment_dir(self.current_output_dir)

        # Batch analysis summary: critical-path phase totals across all videos vs.
        # the actual wall clock (the gap shows how much the async pipeline hid).
        if self.batch_timings:
            n = len(self.batch_timings)
            tot_inf = sum(t.get('inference', 0) for t in self.batch_timings)
            tot_seg = sum(t.get('segmentation', 0) for t in self.batch_timings)
            tot_csv = sum(t.get('csv', 0) for t in self.batch_timings)
            tot_frames = sum(t.get('frames_sampled', 0) for t in self.batch_timings)
            tot_tracks = sum(t.get('tracks', 0) for t in self.batch_timings)
            tot_dets = sum(t.get('detections', 0) for t in self.batch_timings)
            tot_accel_skip = sum(t.get('accelerated_skipped_seconds', 0) for t in self.batch_timings)
            logger.info(f"[batch] {n} videos | {tot_tracks} tracks, {tot_dets} detections, "
                  f"{tot_frames} frames sampled | processing(loop)={tot_inf:.1f}s "
                  f"segmentation={tot_seg:.1f}s csv={tot_csv:.2f}s | "
                  f"video time skipped by acceleration={tot_accel_skip:.1f}s | wall clock={time_str}")

        # Close processing window and show completion popup with both time and detections
        if tour := getattr(self.win, "_guided_tour", None):
            tour.before_processing_complete_dialog()
        self.progress_display_dialog.close()
        msg = QMessageBox()
        msg.setWindowTitle("Processing Complete")
        # total_detections is the number of tracks (one per shark), not raw detections —
        # label it as such. The [batch] log line reports both track and detection counts.
        text = f"Processing completed!\n\nSharks detected: {total_detections}\nTime taken: {time_str}"
        if self.failed_videos:
            import log_config
            msg.setWindowTitle("Processing Finished With Errors")
            msg.setIcon(QMessageBox.Icon.Warning)
            failed_lines = "\n".join(f"• {name}: {err}" for name, err in self.failed_videos)
            text = (f"Processing finished, but {len(self.failed_videos)} video(s) FAILED and were "
                    f"not analysed (their 0 detections mean nothing):\n{failed_lines}\n\n"
                    f"Sharks detected in the other videos: {total_detections}\nTime taken: {time_str}")
            if log_config.log_file_path:
                text += f"\n\nDetails are in the log:\n{log_config.log_file_path}"
        msg.setText(text)
        msg.exec()
        if tour := getattr(self.win, "_guided_tour", None):
            tour.acknowledge_processing_complete()
        # else:
        #     _, track = self.sorted_tracks[self.current_detection_index]
        #     if track['longest_conf'] < self.low_confidence_threshold:
        #         self.low_confidence_warning.setVisible(True)
        #     else:
        #         self.low_confidence_warning.setVisible(False)

    def update_timer(self):
        if self.timer_label:
            self.elapsed_time += 1
            hours, remainder = divmod(self.elapsed_time, 3600)
            minutes, seconds = divmod(remainder, 60)
            self.timer_label.setText(f"{hours:02d}:{minutes:02d}:{seconds:02d}")

    def update_frame_display(self, q_image):
        # First frame of this video arrived — switch the busy bar back to determinate.
        if getattr(self, "_awaiting_first_frame", False):
            self._awaiting_first_frame = False
            if getattr(self, "progress_bar", None) is not None:
                self.progress_bar.setRange(0, 100)
        if q_image is None or q_image.isNull():
            return
        pixmap = QPixmap.fromImage(q_image)
        # Scale to the label's size in device pixels so the preview is sharp on
        # Retina/HiDPI screens (was logical pixels, i.e. half resolution at 2x; audit A4).
        dpr = self.frame_display.devicePixelRatioF()
        scaled_pixmap = pixmap.scaled(
            self.frame_display.size() * dpr,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        scaled_pixmap.setDevicePixelRatio(dpr)
        self.frame_display.setPixmap(scaled_pixmap)
        self.frame_display.show()


    # --- API for the shell ------------------------------------------------------------

    def remove_output_dir(self):
        """Delete the run folder (Settings' clean-up option on Home / quit)."""
        if hasattr(self, 'current_output_dir') and self.current_output_dir:
            try:
                if os.path.exists(self.current_output_dir):
                    shutil.rmtree(self.current_output_dir)
                    logger.info(f"Cleaned up output directory: {self.current_output_dir}")
            except Exception as e:
                logger.error(f"Error cleaning up output directory: {str(e)}")

    def reset_run(self):
        """Back to Home: forget the finished run (queue, counters, tracks, timer)."""
        self.is_processing = False
        # Reset progress indicators
        self.timer.stop()
        self.elapsed_time = 0
        self.video_queue = []
        self.current_video_index = 0
        self.processed_videos = 0
        self.tracks = {}

    def shutdown(self):
        """Window closing: stop the idle worker thread (bounded wait)."""
        if self.processing_thread:
            retire_thread(self.processing_thread, self.processing_worker, delete=False)


class ProgressDialog(QDialog):
    """The non-modal Processing Preview: live frame, progress bar, status, timer and
    Cancel. Closing it while a run is going asks to cancel instead."""

    def __init__(self, parent, status, on_cancel, is_running, on_close_while_running):
        super().__init__(parent)
        self._is_running = is_running
        self._on_close_while_running = on_close_while_running
        dlg = self
        dlg.setWindowTitle("Processing Preview")
        dlg.setModal(False)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(8, 8, 8, 8)

         # Frame display
        self.frame_display = QLabel()
        self.frame_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # A QLabel's minimum size follows its pixmap, and the pixmap is rescaled to the
        # label's size on every frame, so the dialog could grow but never shrink back.
        # Ignored + a 1 px minimum lets the layout decide the size (audit A5).
        self.frame_display.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.frame_display.setMinimumSize(1, 1)
        self.frame_display.hide()

        # Progress bar (initially hidden)
        self.progress_bar = QProgressBar()
        self.progress_bar.hide()

        # Progress status bar
        self.progress_status_label = QLabel(status or "")
        self.progress_status_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.progress_status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.progress_status_label.hide()

        # Timer label (initially hidden)
        self.timer_label = QLabel("00:00:00")
        self.timer_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.timer_label.hide()

        # Layout for progress information
        self.progress_info = QHBoxLayout()
        self.progress_info.addWidget(self.progress_status_label, 1)
        self.progress_info.addWidget(self.timer_label)

        self.cancel_button = QPushButton("Cancel Processing")
        self.cancel_button.clicked.connect(on_cancel)

        layout.addWidget(self.frame_display, 1)
        layout.addWidget(self.progress_bar)
        layout.addLayout(self.progress_info)
        layout.addWidget(self.cancel_button)

        dlg.setLayout(layout)
        # Open at a size that fits the screen (was a fixed 800x600), centred on the window.
        avail = (parent.screen() or QApplication.primaryScreen()).availableGeometry()
        dlg.resize(min(800, int(avail.width() * 0.8)), min(600, int(avail.height() * 0.8)))
        dlg.move(parent.geometry().center() - dlg.rect().center())

    def closeEvent(self, event):
        if self._is_running():
            event.ignore()
            self._on_close_while_running()
        else:
            super().closeEvent(event)
