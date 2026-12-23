"""Review: the detection and history tables, labels, edit mode, saving and upload
(refactor step 8). Mixed into ``ReviewPage``; ``self`` is the page."""
from datetime import datetime, timezone
from pathlib import Path
import os

import cv2
from PyQt6.QtCore import QTimer, QUrl, Qt
from PyQt6.QtGui import QColor, QDesktopServices
from PyQt6.QtWidgets import (QHeaderView, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem)

from log_config import get_logger
import review_status as rs
import utility

from sharkeye.settings import get_detection_labels
from sharkeye.storage.experiment import (LABEL_MISSING_COLUMNS, LABEL_MISSING_CSV,
                                         LABEL_TRACK_NOT_FOUND, format_experiment_date)
from sharkeye.ui.pages.common import experiment_store
from sharkeye.ui.upload import start_background_upload
from sharkeye.ui.widgets import TrackingComboBox

logger = get_logger("sharkeye.app")


class ReviewTableMixin:
    def populate_label_combo(self, combo, current_label):
        labels = get_detection_labels(self.win.settings_obj)
        combo.clear()
        items = list(labels)
        if current_label and current_label not in items:
            items.append(current_label)
        combo.addItems(items)
        if current_label:
            combo.setCurrentText(current_label)
        elif items:
            combo.setCurrentIndex(0)

    def refresh_label_combos(self):
        for table in (self.detection_list, self.historical_items):
            if table is None:
                continue
            for row in range(table.rowCount()):
                combo = table.cellWidget(row, 6)
                if combo is None:
                    continue
                current = combo.currentText()
                combo.blockSignals(True)
                self.populate_label_combo(combo, current)
                combo.blockSignals(False)

    def show_detection(self, index): # Not in Use
        if 0 <= index < len(self.sorted_tracks):
            self.current_detection_index = index
            key, track = self.sorted_tracks[index]
            
            # Create frames with bounding boxes for the entire track
            track_frames = []
            for pos, frame in zip(track['positions'], track['frames']):
                x, y, w, h = pos
                frame_with_box = frame.copy()
                cv2.rectangle(frame_with_box, 
                             (int(x - w/2), int(y - h/2)), 
                             (int(x + w/2), int(y + h/2)), 
                             (0, 255, 0), 2)
                track_frames.append(frame_with_box)
            
            # Show track frames in the player
            self.frame_player.set_frames(track_frames)
            self.update_frame_elements()
            QTimer.singleShot(0, self.update_frame_elements)
            self.show_confidence_warning()
            self.highlight_current_detection()
        else:
            logger.error(f"Error: Invalid detection index: {index}")
            self.show_no_detections_message()

    def show_no_detections_message(self):
        self.frame_player.clear()
        self.frame_player.setText("No detections available")

    def update_detection_list(self):
        # Use a table format for the detection list, matching the historical items table
        labels = ['Experiment', 'Video', 'ID', 'Time', 'Confidence', 'Length', 'Label', '']
        self.detection_list.setRowCount(0)
        self.detection_list.clearContents()
        self.detection_list.setHorizontalHeaderLabels(labels)

        for index, (key, track) in enumerate(self.sorted_tracks):
            try:
                experiment_disp = getattr(self, "current_experiment", "")
                if experiment_disp:
                    experiment_disp = format_experiment_date(experiment_disp, to_human=True)
                else:
                    experiment_disp = ""

                video_basename = Path(track['video_name']).name
                track_id = track['unique_id']
                timestamp = track['longest_timestamp'] if 'longest_timestamp' in track else track['timestamps'][0]
                time_str = datetime.fromtimestamp(timestamp / 1000, timezone.utc).strftime("%M:%S")
                conf_longest = track.get('longest_conf', 0.0)
                len_high_conf = track.get('longest_length', 0.0)
                label = self.historical_label_changes.get(
                    (getattr(self, "current_experiment", ""), track['video_name'], track['csv_name'], track_id),
                    track.get('label', 'Shark'),
                )

                row_position = self.detection_list.rowCount()
                self.detection_list.insertRow(row_position)
                values = [
                    experiment_disp,
                    video_basename,
                    str(track_id),
                    time_str,
                    f"{conf_longest:.2f}",
                    f"{len_high_conf:.1f}ft",
                    label
                ]
                for col, value in enumerate(values):
                    if col == 6:
                        combo = TrackingComboBox()
                        self.populate_label_combo(combo, label)
                        combo.currentIndexChanged.connect(
                            lambda _index, idx=index, combo=combo: self._update_label_from_table(idx, combo)
                        )
                        self.detection_list.setCellWidget(row_position, col, combo)
                    else:
                        cell = QTableWidgetItem(value)
                        cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        if col == 4 and conf_longest < 0.65:
                            cell.setForeground(QColor('red'))
                        self.detection_list.setItem(row_position, col, cell)

                self.detection_list.item(row_position, 0).setData(Qt.ItemDataRole.UserRole, index)
            except KeyError as e:
                logger.warning(f"Missing key in track data: {e}")
            except Exception as e:
                logger.error(f"Error creating table row for track: {str(e)}")

        self._size_review_columns(self.detection_list)

        self.highlight_current_detection()

    def _update_label_from_table(self, index, combo):
        # Update label in sorted_tracks when changed from table dropdown
        if 0 <= index < len(self.sorted_tracks):
            key, track = self.sorted_tracks[index]
            new_label = combo.currentText()
            track['label'] = new_label
            logger.info(f"Label updated for track {key} to {new_label}")
    
    def mark_for_deletion(self):
        # Resolve the row from the clicked trash button itself. Clicking a cell
        # widget does not move the table selection, so currentRow() could name a
        # different track than the one the user clicked.
        button = self.sender()
        row = -1
        if isinstance(button, QPushButton):
            for r in range(self.historical_items.rowCount()):
                if self.historical_items.cellWidget(r, 7) is button:
                    row = r
                    break
        if row < 0:
            row = self.historical_items.currentRow()
        if row < 0 or self.historical_items.item(row, 0) is None:
            QMessageBox.warning(self.win, "Mark for Deletion", "No track selected.")
            return

        def _cell_text(col):
            cell = self.historical_items.item(row, col)
            return cell.text() if cell is not None else ""

        video_txt = _cell_text(1) or "unknown video"
        track_txt = _cell_text(2)
        time_txt = _cell_text(3)
        desc = f"track {track_txt} in {video_txt}" if track_txt else video_txt
        if time_txt:
            desc += f" at {time_txt}"

        # Show which track will go, so a wrong click can be caught.
        self.historical_items.selectRow(row)
        reply = QMessageBox.question(
            self.win,
            "Confirm Deletion",
            f"Delete {desc}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )

        if reply == QMessageBox.StandardButton.Yes:
            experiment, video_name, csv_name, track_id = self.historical_items.item(row, 0).data(Qt.ItemDataRole.UserRole)
            key = (experiment, video_name, csv_name, int(track_id))
            self.historical_label_changes[key] = "Delete"

            # Remove the row from the QTableWidget
            self.historical_items.removeRow(row)
            self.historical_items.selectRow(max(0, row - 1))
            self._update_unreviewed_count()
            self.show_historical_gif()

    def delete_track(self, experiment, csv_name, track_id):
        """
        Delete a track given (experiment, csv_name, track_id).
        Removes images and CSV row for the specified track.
        Before deleting files, disables the GIF display if showing the deleted track.
        """
        # Detach files from player 
        self.frame_player.clear_frame()

        if experiment_store().delete_track(experiment, csv_name, track_id):
            # That was the experiment's last track: its whole folder is gone.
            self.sort_tracks()
            self.setup_review_dropdown()
            self.render_historical_experiments()
            return

        # Remove from in-memory tracks and update detection list
        for video_name in list(self.win.processing.tracks.keys()):
            self.win.processing.tracks[video_name] = {
                tid: t for tid, t in self.win.processing.tracks[video_name].items()
                if int(tid) != int(track_id)
            }
            if not self.win.processing.tracks[video_name]:
                del self.win.processing.tracks[video_name]

        self.sort_tracks()
        self.setup_review_dropdown()
        self.render_historical_experiments()

    def show_selected_detection(self):
        # For QTableWidget, get the selected row and show that detection
        if isinstance(self.detection_list, QTableWidget):
            selected_ranges = self.detection_list.selectedRanges()
            if selected_ranges:
                row = selected_ranges[0].topRow()
                index = self.detection_list.item(row, 0).data(Qt.ItemDataRole.UserRole)
                if index != self.current_detection_index:
                    self.show_detection(index)
                    self.show_confidence_warning()
        else:
            # Fallback for QListWidget (shouldn't be used anymore)
            selected_items = self.detection_list.selectedItems()
            if selected_items:
                index = selected_items[0].data(Qt.ItemDataRole.UserRole)
                if index != self.current_detection_index:
                    self.show_detection(index)
                    self.show_confidence_warning()

    def highlight_current_detection(self):
        # For QTableWidget, select the row corresponding to current_detection_index
        for row in range(self.detection_list.rowCount()):
            item = self.detection_list.item(row, 0)
            if item is None:
                continue
            index = item.data(Qt.ItemDataRole.UserRole)
            if index is None:
                continue
            if index == self.current_detection_index:
                self.detection_list.selectRow(row)
                self.detection_list.scrollToItem(item)
            # else:
            #     self.detection_list.selectRow(row)
            #     #self.detection_list.setRangeSelected(
            #     #     QTableWidgetSelectionRange(0, row, self.detection_list.columnCount(), row))
            #         # self.detection_list.visualItemRect(self.detection_list.item(row, 0)), False

    def update_label(self, combo, row):
        # Rows shift after a track is deleted, so the index captured when the
        # combo was built can be stale: resolve the row from the combo itself.
        for r in range(self.historical_items.rowCount()):
            if self.historical_items.cellWidget(r, 6) is combo:
                row = r
                break
        if row < 0 or row >= self.historical_items.rowCount() or self.historical_items.item(row, 0) is None:
            return
        experiment, video_name, csv_name, track_id = self.historical_items.item(row, 0).data(Qt.ItemDataRole.UserRole)
        key = (experiment, video_name, csv_name, int(track_id))
        new_label = combo.currentText()
        self.historical_label_changes[key] = new_label

        if self.historical_label_changes[key] is None:
            pass
        if self.historical_label_changes[key] == combo.previous_text:
            del self.historical_label_changes[key]
        self._update_unreviewed_count()

        
        # if not self.sorted_tracks:
        #     print("Error: No sorted tracks available. Cannot update label.")
        #     return

        # Refresh the preview for the newly-labeled selection. The visible historical
        # table already reflects the change (the user edited its combo directly), so
        # we only refresh the GIF/MP4 preview here. We deliberately do NOT rebuild the
        # hidden detection_list from sorted_tracks — that was pointless (the table is
        # hidden), noisy, and dropped to "0 tracks" when viewing history without a
        # fresh inference. Guarded so a relabel can never take down the app.
        try:
            self.show_historical_gif()
        except Exception as e:
            logger.error(f"Error refreshing preview after label change: {e}")
        
    def sort_tracks(self):
        # Flatten all tracks from all videos into a single list
        all_tracks = []
        for video_name, video_tracks in self.win.processing.tracks.items():
            csv_name = f"{Path(video_name).name}.csv"
            full_video_name = video_name
            for video_path in self.win.processing.video_queue:
                if Path(video_path).name == Path(video_name).name:
                    full_video_name = video_path
                    break
            for track_id, track in video_tracks.items():
                track_info = {
                    'video_name': full_video_name,
                    'csv_name': csv_name,
                    'track_id': track_id,
                    **track  # Include all track information
                }
                all_tracks.append((f"{video_name}_{track_id}", track_info))
        
        self.sorted_tracks = sorted(
            all_tracks,
            key=lambda x: (x[1]['video_name'], x[1]['timestamps'][0], x[1]['id'])
        )

        logger.info(f"Sorted {len(self.sorted_tracks)} tracks across {len(self.win.processing.tracks)} videos")

    def _apply_review_ui_state(self):
        confirming = self.confirming_detections
        has_items = self.historical_items.rowCount() > 0

        self.confirm_detections_button.setVisible(confirming)
        self.edit_tracks_button.setVisible(not confirming)
        self.save_changes_button.setVisible(not confirming)

        if confirming:
            self.confirm_detections_button.setEnabled(has_items)
        else:
            self.edit_tracks_button.setEnabled(True)
            self.edit_tracks_button.setText("Cancel Changes" if self.edit_mode else "Edit Tracks")
            self.save_changes_button.setEnabled(self.edit_mode and has_items)

        for r in range(self.historical_items.rowCount()):
            label_combo = self.historical_items.cellWidget(r, 6)
            delete_button = self.historical_items.cellWidget(r, 7)
            if label_combo:
                label_combo.setEnabled(self.edit_mode or confirming)
            if delete_button:
                delete_button.setEnabled(self.edit_mode and not confirming)

        self.toggle_dropdown_display()

        if self.win.stack_widget.currentWidget() == self.win.review_widget:
            # Allow home when there is nothing to confirm (no detections)
            show_home_button = (not confirming) or (not self.sorted_tracks)
            self.win.banner_left_button.setVisible(show_home_button)
            self.win.banner_left_button.setEnabled(show_home_button)

    def _is_edit_mode(self):
        return self.edit_mode

    def _set_edit_state(self, enabled):
        self.edit_mode = enabled
        self._apply_review_ui_state()

    def _cancel_edit_changes(self):
        self.historical_label_changes = {}
        self.edit_mode = False
        self.render_historical_experiments()
        self.update_detection_list()

    def toggle_edit_state(self, set_state=None):
        if set_state is True:
            self._set_edit_state(True)
        elif set_state is False:
            self._set_edit_state(False)
        elif self._is_edit_mode():
            self._cancel_edit_changes()
        else:
            self._set_edit_state(True)

    def toggle_review_buttons(self, enable):
        self.historical_items.setEnabled(enable)
        self.toggle_display_switch.setEnabled(enable)
        self.toggle_display_switch.setChecked(enable)
        self.toggle_display_switch.setVisible(enable)
        self.mask_icon.setVisible(enable)
        self.box_icon.setVisible(enable)
        if not enable:
            self.mask_active = False
        self._update_edit_frame_button()
        self._apply_review_ui_state()

    def confirm_detections(self):
        if not self._save_historical_label_changes(confirm_always=True):
            return False
        self._enter_normal_review_mode()
        return True

    def _enter_normal_review_mode(self):
        self.confirming_detections = False
        self.reviewing_history = True
        self.edit_mode = False
        experiment = (
            os.path.basename(self.win.processing.current_output_dir)
            if getattr(self.win.processing, "current_output_dir", None)
            else None
        )
        if experiment:
            self.setup_review_dropdown(select_experiment=experiment)
        else:
            self.setup_review_dropdown(select_newest=True)
        self.render_historical_experiments()
        self._enable_review_frame_controls()

    REVIEW_LABEL_COLUMN_WIDTH = 160

    def _size_review_columns(self, table):
        """Video takes the spare width; the short columns hug their contents; Label is a
        fixed width (audit A8: every column used to Stretch, so "Time" got 325 px while
        long video names could not grow). Long names are elided in the middle."""
        header = table.horizontalHeader()
        table.resizeColumnsToContents()
        for col in range(table.columnCount()):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        table.setColumnWidth(6, self.REVIEW_LABEL_COLUMN_WIDTH)
        table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        table.verticalHeader().setVisible(False)

    def switch_detection_list(self, show_historical=False):
        current_list = self.historical_items if show_historical else self.detection_list
        other_list = self.detection_list if show_historical else self.historical_items

        other_list.hide()
        current_list.show()
        QTimer.singleShot(0, self._initial_review_split)

        if current_list.rowCount() > 0:
            current_list.setCurrentCell(0, 0)
            if not show_historical:
                self.toggle_review_buttons(enable=True)
                self.show_detection(self.current_detection_index)
                self.review_dropdown.hide()
            else:
                self.toggle_review_buttons(enable=True)
                self.update_detection_list()
                self.toggle_dropdown_display()
        else:
            self.toggle_review_buttons(enable=False)
            self.show_no_detections_message()

    def set_current_label_combo(self):
        """
        Set self.label_combo to the QComboBox found in the currently selected row.
        Works for both historical (historical_items) and current detections (detection_list).
        """
        table = self.historical_items # if getattr(self, "reviewing_history", False) else self.detection_list
        if table is None:
            return

        row = table.currentRow()
        if row < 0:
            return

        combo = table.cellWidget(row, 6)
        if combo is None:
            return

        # Assign and preserve previous text for change detection
        self.label_combo = combo # 

    # Role on a row's column-0 item holding the track's saved review_status.
    REVIEW_STATUS_ROLE = Qt.ItemDataRole.UserRole + 1

    def _review_order(self):
        order = getattr(self, "review_order_combo", None)
        value = order.currentData() if order is not None else None
        return value if value in rs.REVIEW_ORDERS else rs.DEFAULT_REVIEW_ORDER

    def _on_review_order_changed(self, _index=None):
        self.win.settings_obj.review_order = self._review_order()
        # Pending (unsaved) label edits live in historical_label_changes, keyed by track,
        # so re-rendering in the new order keeps them.
        self.render_historical_experiments()

    def _update_unreviewed_count(self):
        """Show how many tracks in the open experiment no reviewer has checked yet.

        A track counts as unreviewed when its saved review_status is 'unreviewed' and it
        has no pending label edit; 'Confirm Detections' or a saved edit clears it."""
        label = getattr(self, "unreviewed_count_label", None)
        if label is None:
            return
        total = self.historical_items.rowCount()
        unreviewed = 0
        for r in range(total):
            item = self.historical_items.item(r, 0)
            if item is None:
                continue
            status = rs.normalize_review_status(item.data(self.REVIEW_STATUS_ROLE))
            key_data = item.data(Qt.ItemDataRole.UserRole)
            pending = False
            if key_data:
                experiment, video_name, csv_name, track_id = key_data
                pending = (experiment, video_name, csv_name, int(track_id)) in self.historical_label_changes
            if status == rs.STATUS_UNREVIEWED and not pending:
                unreviewed += 1
        if total == 0:
            label.setText("")
        elif unreviewed == 0:
            label.setText(f"All {total} tracks reviewed")
        else:
            label.setText(f"{unreviewed} of {total} tracks unreviewed")
        
    def show_confidence_warning(self):
        # if self.reviewing_history:
        row = self.historical_items.currentRow()
        # When an experiment has no detections the table is empty, currentRow()
        # is -1 and item(-1, 4) is None -> guard so we don't crash building the
        # historical list (previously: "'NoneType' object has no attribute 'text'").
        conf_item = self.historical_items.item(row, 4) if row >= 0 else None
        if conf_item is None:
            self.low_confidence_warning.setVisible(False)
            return
        try:
            conf = float(conf_item.text())
        except (TypeError, ValueError):
            self.low_confidence_warning.setVisible(False)
            return
        self.low_confidence_warning.setVisible(conf < self.low_confidence_threshold)

    def export_results(self):
        """Persist the reviewer's queued label/deletion changes back to the per-video CSVs.

        NOTE: this is wired to the "Save Changes" button. It intentionally only flushes
        `historical_label_changes` — the older "export all tracks to a user-chosen CSV
        file" feature was gated behind a `reviewing_history` flag that no longer exists
        and its (unreachable) code was removed. If a standalone CSV export is wanted
        again, reintroduce it as its own action rather than overloading Save Changes.
        """
        self._save_historical_label_changes()

    def _save_historical_label_changes(self, allow_no_changes=False, confirm_always=False):
        """
        Persist queued label changes into their corresponding historical CSV files.
        Keys in self.historical_label_changes are (experiment, video_name, csv_name, track_id).
        Returns True on success (including no-op when allow_no_changes), False on cancel or failure.
        """
        if confirm_always:
            reply = QMessageBox.question(
                self.win,
                "Confirm Detections",
                "Save changes to experiment results?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.No:
                return False
            # No early return when nothing was edited: accepting every detection as
            # correct is a confirmation too, and must still reach the saved/upload step.
        elif not self.historical_label_changes:
            if allow_no_changes:
                return True
            QMessageBox.information(self.win, "No Changes", "There are no label changes to save.")
            return False

        if not confirm_always:
            reply = QMessageBox.question(
                self.win,
                "Save Changes",
                "Save changes to experiment results?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )

            if reply == QMessageBox.StandardButton.No:
                return False
        
        store = experiment_store()
        failures = []
        updated_files = set()
        experiments_with_changes = set()

        for key, new_label in list(self.historical_label_changes.items()):
            experiment, video_name, csv_name, track_id = key
            if new_label == "Delete":
                self.delete_track(experiment, csv_name, track_id)
                del self.historical_label_changes[key]
                # A deletion changes the CSV too, so it must reach the auto-upload.
                experiments_with_changes.add(store.experiment_dir(experiment))
                continue
            try:
                outcome, csv_path = store.set_track_label(experiment, csv_name, track_id, new_label)
                if outcome == LABEL_MISSING_CSV:
                    failures.append(f"Missing CSV: {csv_path}")
                    continue
                if outcome == LABEL_MISSING_COLUMNS:
                    failures.append(f"CSV missing columns in {csv_path}")
                    continue
                if outcome == LABEL_TRACK_NOT_FOUND:
                    failures.append(f"Track {track_id} not found in {csv_path}")
                else:
                    updated_files.add(str(csv_path))
                    # Remove from pending
                    del self.historical_label_changes[key]
                experiments_with_changes.add(store.experiment_dir(experiment))
            except Exception as e:
                failures.append(f"{csv_name} (Track {track_id}): {e}")
        
        # "Confirm Detections" accepts every remaining track as shown: mark the open
        # experiment's unreviewed tracks 'confirmed' (low-confidence ones stay unreviewed
        # until a reviewer picks a label; see rs.status_on_confirm_all).
        if confirm_always and getattr(self, "current_experiment", None):
            exp_root = store.experiment_dir(self.current_experiment)
            try:
                confirmed = store.confirm_unreviewed_tracks(self.current_experiment)
                if confirmed:
                    experiments_with_changes.add(exp_root)
            except Exception as e:
                failures.append(f"Could not record confirmation for {self.current_experiment}: {e}")

        # Auto-upload after "Save Changes". After "Confirm Detections" the upload is
        # handled by the "Saved to …" step below, whether or not anything was edited.
        if not confirm_always and self._auto_upload_enabled():
            exps = sorted(experiments_with_changes)
            logger.info(f"[upload] Auto-upload enabled; {len(exps)} experiment(s) with changes to upload")
            if exps:
                start_background_upload(self.win, exps, api_url=self.win.api_url, skip_if_unchanged=True)

        # Feedback
        if failures and updated_files:
            QMessageBox.warning(
                self.win,
                "Partial Save",
                "Some changes were saved, but a few failed:\n\n" + "\n".join(failures[:10])
                + ("\n..." if len(failures) > 10 else "")
            )
            return False
        elif failures:
            QMessageBox.critical(
                self.win,
                "Save Failed",
                "Could not save changes:\n\n" + "\n".join(failures[:15])
                + ("\n..." if len(failures) > 15 else "")
            )
            return False

        if confirm_always:
            self.update_detection_list()
            self._show_saved_and_upload_step(experiments_with_changes)
        elif not allow_no_changes:
            QMessageBox.information(
                self.win,
                "Changes Saved",
                "All label changes were saved back to their CSV files."
            )
            self.update_detection_list()
            self._set_edit_state(False)
        elif updated_files:
            self.update_detection_list()
        return True
    def _auto_upload_enabled(self):
        return self.win.settings_obj.enable_auto_upload

    def _show_saved_and_upload_step(self, changed_experiments=()):
        """After Confirm Detections: say where results were saved, and offer upload
        (or start it, when auto-upload is on)."""
        out = getattr(self.win.processing, "current_output_dir", None)
        exp_dir = Path(out) if out and os.path.isdir(out) else None
        targets = {str(e) for e in changed_experiments}
        if exp_dir is not None:
            targets.add(str(exp_dir))
        shown = exp_dir if exp_dir is not None else Path(utility.get_results_dir())

        box = QMessageBox(self.win)
        box.setWindowTitle("Results Saved")
        text = f"Your reviewed results are saved on this computer in:\n{shown}"
        upload_btn = None
        if self._auto_upload_enabled() and targets:
            start_background_upload(self.win, sorted(targets), api_url=self.win.api_url, skip_if_unchanged=True)
            text += "\n\nAutomatic cloud upload is on: uploading to the SharkEye team in the background."
        elif targets:
            text += ("\n\nUpload to cloud shares these results (frames, labels, measurements) with "
                     "the SharkEye development team to improve the model.")
            upload_btn = box.addButton("Upload to cloud", QMessageBox.ButtonRole.ActionRole)
        open_btn = box.addButton("Open folder", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.setText(text)
        box.exec()
        clicked = box.clickedButton()
        if clicked is open_btn:
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(shown))):
                QMessageBox.warning(self.win, "Open Folder",
                                    f"Could not open the folder automatically. Results are saved in:\n\n{shown}")
        elif upload_btn is not None and clicked is upload_btn:
            start_background_upload(self.win, sorted(targets), api_url=self.win.api_url)
