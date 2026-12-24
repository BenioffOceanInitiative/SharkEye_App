"""Review: the experiment dropdown, the history rows and the experiment note
(refactor step 8). Mixed into ``ReviewPage``; ``self`` is the page."""
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QDialog, QDialogButtonBox, QLineEdit, QMessageBox, QPushButton,
                             QVBoxLayout)

from log_config import get_logger
from utility import resource_path
import review_status as rs
from theme import FLAT_ICON_BUTTON, colored_svg_icon, theme_icon_color

from sharkeye.formatting import _csv_value_is_empty
from sharkeye.storage.experiment import read_experiment_note, write_experiment_note
from sharkeye.ui.pages.common import experiment_store
from sharkeye.ui.widgets import TrackingComboBox
from sharkeye.ui.pages.review import tree as tcol

logger = get_logger("sharkeye.app")


class HistoryMixin:
    def _insert_historical_row(self, video_item, item):
        """Add one shark row (built by render_historical_experiments) under its video."""
        tree = self.historical_items
        label = item['label']
        conf_longest = item['confidence']
        status = item['review_status']
        values = (
            str(item['track_id']),
            item['time_str'],
            f"{conf_longest:.2f}",
            f"{item['display_length']:.1f}ft",
        )
        info = {
            'experiment': self.current_experiment,
            'video_path': item['video_path'],
            'video_basename': item['video_basename'],
            'csv_name': item['csv_name'],
            'track_id': item['track_id'],
            'review_status': status,
            'confidence': conf_longest,
        }
        track = tree.add_track(video_item, values, info)

        status_tip = f"Review status: {status}"
        if rs.is_low_confidence_label(label):
            status_tip += " (below the detection threshold: pick a label)"
        for col in (tcol.COL_ID, tcol.COL_TIME, tcol.COL_CONF, tcol.COL_LENGTH):
            track.setToolTip(col, status_tip)
        if conf_longest < 0.65:
            track.setForeground(tcol.COL_CONF, QColor('red'))

        # Label dropdown
        combo = TrackingComboBox()
        self.populate_label_combo(combo, label)
        # The SAVED label: picking it again cancels a pending edit (update_label),
        # even after a re-render that shows the pending label.
        combo.previous_text = item.get('saved_label', label)
        if combo.findText(combo.previous_text) < 0:
            combo.addItem(combo.previous_text)  # e.g. "Low confidence"
        combo.setToolTip(status_tip)
        combo.currentIndexChanged.connect(
            lambda _index, combo=combo: self.update_label(combo, -1)
        )
        tree.setItemWidget(track, tcol.COL_LABEL, combo)

        # Delete button
        del_button = QPushButton("")
        del_button.setIcon(colored_svg_icon(resource_path("assets/images/trash-fill.svg"), theme_icon_color()))
        del_button.setStyleSheet(FLAT_ICON_BUTTON)
        del_button.setToolTip(f"Delete track {item['track_id']}")
        del_button.clicked.connect(self.mark_for_deletion)
        tree.setItemWidget(track, tcol.COL_DELETE, del_button)
        return track

    def render_historical_experiments(self):
        # Render Historical Experiments and add to List
        self.historical_items.clear_tracks()

        experiment_folder = self.review_dropdown.currentData(Qt.ItemDataRole.UserRole)
        if not experiment_folder:
            self.toggle_review_buttons(enable=False)
            return

        self.current_experiment = experiment_folder

        store = experiment_store()

        try:
            # newest-first
            det_dir = store.detection_dir(self.current_experiment)
            gif_dir = store.subdir(self.current_experiment, "tracking_gifs")

            if not (det_dir.exists() and gif_dir.exists()):
                logger.error("Error")

            # each CSV can contain multiple tracks (rows) → iterate rows!
            # Rows are collected first, then ordered and inserted (see _review_order).
            review_rows = []
            for csv_path in store.list_detection_csvs(self.current_experiment):
                csv_name = csv_path.name
                try:
                    df = store.read_csv(csv_path)
                except Exception as e:
                    logger.error(f"Error reading {csv_path}: {e}")
                    continue

                # Create one item per track (row)
                for index, row in df.iterrows():
                    try:
                        video_path_str = str(row.get('video_name', ''))
                        video_basename = Path(video_path_str).name
                        track_id = int(row.get('Track Id'))
                        # Show the timestamp of the frame the LENGTH was measured on (the
                        # "longest" frame), so Length Time / Confidence / Length all refer
                        # to the same frame. Fall back to the highest-conf timestamp for
                        # legacy CSVs written before this column existed.
                        length_ts = row.get('Longest Length Timestamp', '')
                        if _csv_value_is_empty(length_ts):
                            length_ts = row.get('Highest Conf Timestamp', '')
                        time_str = str(length_ts)
                        conf_longest = float(row.get('Confidence of Longest Length', 0.0))
                        len_high_conf = float(row.get('Highest Confidence Length', 0.0))
                        # Prefer the canonical 'Length (ft)' column (already resolves
                        # manual > SAM). Fall back to the manual/SAM precedence for legacy
                        # CSVs written before the column existed.
                        canonical_len = row.get('Length (ft)', '')
                        manual_ft = row.get('manual_length_ft', '')
                        if not _csv_value_is_empty(canonical_len):
                            display_length = float(canonical_len)
                        elif not _csv_value_is_empty(manual_ft):
                            display_length = float(manual_ft)
                        else:
                            display_length = len_high_conf
                        saved_label = row.get('Label', 'Shark')
                        if _csv_value_is_empty(saved_label):
                            saved_label = 'Shark'
                        label = self.historical_label_changes.get(
                            (self.current_experiment, video_path_str, csv_name, track_id),
                            saved_label,
                        )
                        review_rows.append({
                            'confidence': conf_longest,
                            'video_path': video_path_str,
                            'video_basename': video_basename,
                            'csv_name': csv_name,
                            'track_id': track_id,
                            'time_str': time_str,
                            'display_length': display_length,
                            'label': label,
                            'saved_label': saved_label,
                            # Legacy CSVs have no review_status: they read as unreviewed.
                            'review_status': rs.normalize_review_status(row.get('review_status')),
                        })
                    except Exception as e:
                        logger.error(f"Error creating historical row item from {csv_path}: {e}")

            # One row per video, its sharks beneath it. The review order (lowest
            # confidence first by default, or order seen in the video) applies to the
            # sharks within each video.
            collapsed = getattr(self, "_collapsed_videos", set())
            for video_path, video_rows in rs.group_review_rows(review_rows, self._review_order()):
                video_item = self.historical_items.add_video(
                    video_path, video_rows[0]['video_basename'] if video_rows else "")
                for item in video_rows:
                    try:
                        self._insert_historical_row(video_item, item)
                    except Exception as e:
                        logger.error(f"Error creating historical row for track {item.get('track_id')}: {e}")
                if video_item.childCount() == 0:
                    self.historical_items.takeTopLevelItem(
                        self.historical_items.indexOfTopLevelItem(video_item))
                    continue
                video_item.setExpanded((self.current_experiment, video_path) not in collapsed)

            self._refresh_video_summaries()
            self.historical_items.size_columns()

            self.switch_detection_list(show_historical=True)
            # self.reviewing_history = True
            self._update_unreviewed_count()

            # self.toggle_review_buttons(enable=detections_pres6ent)
            self.show_confidence_warning()
            self.toggle_dropdown_display()
            self._set_edit_state(self.edit_mode)
            self._select_first_historical_row()

        except Exception as e:
            logger.error(f"Error while building historical list: {e}")
            # self.switch_detection_list(show_historical=True)
            # self.reviewing_history = False

            # self.switch_detection_list(show_historical=True)
            # self.reviewing_history = True

    def _select_first_historical_row(self):
        tree = self.historical_items
        first = tree.select_first_track(notify=False)
        if first is not None:
            self._on_track_changed(first)

    def _on_video_collapsed(self, item):
        if self.historical_items.is_video(item):
            self._collapsed_videos.add((getattr(self, "current_experiment", None),
                                        item.data(0, tcol.INFO_ROLE)))

    def _on_video_expanded(self, item):
        if self.historical_items.is_video(item):
            self._collapsed_videos.discard((getattr(self, "current_experiment", None),
                                            item.data(0, tcol.INFO_ROLE)))

    def setup_review_dropdown(self, select_experiment=None, select_newest=False):
        store = experiment_store()
        preserve_folder = None
        if not select_newest and select_experiment is None:
            preserve_folder = self.review_dropdown.currentData(Qt.ItemDataRole.UserRole)

        self.review_dropdown.blockSignals(True)
        self.review_dropdown.clear()
        for experiment in store.list_experiments():
            exp_disp = store.display_name(experiment)
            self.review_dropdown.addItem(exp_disp, experiment)
            idx = self.review_dropdown.count() - 1
            self.review_dropdown.setItemData(idx, exp_disp, Qt.ItemDataRole.ToolTipRole)

        if select_experiment is not None:
            idx = self.review_dropdown.findData(select_experiment, Qt.ItemDataRole.UserRole)
            if idx >= 0:
                self.review_dropdown.setCurrentIndex(idx)
        elif select_newest and self.review_dropdown.count() > 0:
            self.review_dropdown.setCurrentIndex(0)
        elif preserve_folder is not None:
            idx = self.review_dropdown.findData(preserve_folder, Qt.ItemDataRole.UserRole)
            if idx >= 0:
                self.review_dropdown.setCurrentIndex(idx)

        if self.review_dropdown.count() > 0 and self.review_dropdown.currentIndex() < 0:
            self.review_dropdown.setCurrentIndex(0)

        self.current_experiment = self.review_dropdown.currentData(Qt.ItemDataRole.UserRole)
        self.review_dropdown.blockSignals(False)
        self._update_review_dropdown_tooltip()

    def refresh_review_dropdown_item(self, index):
        experiment_folder = self.review_dropdown.itemData(index, Qt.ItemDataRole.UserRole)
        if not experiment_folder:
            return
        exp_disp = experiment_store().display_name(experiment_folder)
        self.review_dropdown.setItemText(index, exp_disp)
        self.review_dropdown.setItemData(index, exp_disp, Qt.ItemDataRole.ToolTipRole)
        if index == self.review_dropdown.currentIndex():
            self._update_review_dropdown_tooltip()

    def _update_review_dropdown_tooltip(self):
        text = self.review_dropdown.currentText()
        self.review_dropdown.setToolTip(text if text else "")

    def edit_experiment_note(self):
        exp_dir = self._current_experiment_dir()
        if exp_dir is None:
            QMessageBox.warning(self.win, "Experiment Note", "No experiment selected.")
            return

        dlg = QDialog(self.win)
        dlg.setWindowTitle("Add Experiment Note")
        dlg_layout = QVBoxLayout(dlg)

        note_edit = QLineEdit()
        note_edit.setText(read_experiment_note(exp_dir))
        note_edit.setPlaceholderText("Enter a note for this experiment...")
        dlg_layout.addWidget(note_edit)

        def refresh_dropdown_note():
            idx = self.review_dropdown.currentIndex()
            if idx >= 0:
                self.review_dropdown.blockSignals(True)
                self.refresh_review_dropdown_item(idx)
                self.review_dropdown.blockSignals(False)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        clear_btn = buttons.addButton("Clear", QDialogButtonBox.ButtonRole.ResetRole)

        def clear_note():
            note_edit.clear()
            write_experiment_note(exp_dir, "")
            refresh_dropdown_note()

        clear_btn.clicked.connect(clear_note)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        dlg_layout.addWidget(buttons)

        dlg.adjustSize()
        dlg.setFixedHeight(dlg.height())
        dlg.setFixedWidth(420)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        write_experiment_note(exp_dir, note_edit.text())
        refresh_dropdown_note()

    def _current_experiment_dir(self):
        folder = None
        if hasattr(self, "review_dropdown"):
            folder = self.review_dropdown.currentData(Qt.ItemDataRole.UserRole)
        if not folder:
            folder = getattr(self, "current_experiment", None)
        if not folder:
            return None
        return experiment_store().experiment_dir(folder)

    def toggle_dropdown_display(self):
        self.review_select_widget.setVisible(self.reviewing_history and not self.confirming_detections)
