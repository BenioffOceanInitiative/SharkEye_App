"""Review: the clip player, its controls and overlays, playback speed and the frame
editor (refactor step 8). Mixed into ``ReviewPage``; ``self`` is the page."""
from pathlib import Path
import json

import cv2
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QColor, QKeySequence, QShortcut
from PyQt6.QtWidgets import (QCheckBox, QColorDialog, QDialog, QDialogButtonBox, QFormLayout,
                             QHBoxLayout, QLabel, QMessageBox, QPushButton, QSlider, QWidget)

from log_config import get_logger
from utility import resource_path
from theme import colored_svg_icon, theme_icon_color

from sharkeye.config import DEFAULT_PLAYBACK_SPEED, PLAYBACK_SPEEDS
from sharkeye.settings import Key
from sharkeye.storage.experiment import format_experiment_date
from sharkeye.ui.pages.common import experiment_store, get_annotation_settings

logger = get_logger("sharkeye.app")


class PlaybackMixin:
    def _enable_review_frame_controls(self):
        """Enable overlay-settings and edit-frame controls on the review screen.

        Skipped while a guided tour is active so the tour can keep locking them.
        """
        if getattr(self.win, "_guided_tour", None) is not None:
            return
        # Re-apply mode visibility so the gear strip appears even with no clip loaded.
        self._on_playback_mode_changed(getattr(self, "_playback_mode", "empty"))
        if hasattr(self, "overlay_settings_button"):
            self.overlay_settings_button.setEnabled(True)
        self._update_edit_frame_button()
        if hasattr(self, "edit_frame_button") and self.edit_frame_button.isVisible():
            self.edit_frame_button.setEnabled(True) 

    def toggle_display_mode(self):
        """Toggle the segmentation mask overlay.

        The mask corresponds to one existing clip frame (the length-source frame), so
        rather than replacing the player with a static image, we seek the scrubber to
        that frame and paint the mask there — the media buttons and scrubber stay usable.
        The mask was preloaded for the selected track in _apply_overlay_boxes."""
        if not self.frame_player.has_mask():
            dlg = QMessageBox(self.win)
            dlg.setWindowTitle("Alert")
            dlg.setText("Error: No mask drawn for this track")
            dlg.exec()
            self.mask_active = False
            self.toggle_display_switch.reset_position()
            self.toggle_display_switch.update()
            self._update_edit_frame_button()
            return

        show_mask = not self.frame_player.mask_visible()
        self.frame_player.set_mask_visible(show_mask)
        self.mask_active = show_mask
        self.gif_active = not show_mask
        self._sync_play_pause_button()
        self.update_frame_elements()
        self._update_edit_frame_button()

    def setup_review_shortcuts(self):
        """Keyboard shortcuts for the Review screen so a reviewer can work without the mouse.

        All shortcuts are scoped to the review widget (WidgetWithChildrenShortcut), so they
        never fire on the Home or processing screens. Reviewing hundreds of detections is the
        app's most repetitive task; play/pause + frame-step + next/prev-detection off the
        keyboard is the biggest single throughput win.

            Space         play / pause the clip
            ← / →         step one frame back / forward (pauses first)
            J / K         previous / next detection in the list
        """
        ctx = Qt.ShortcutContext.WidgetWithChildrenShortcut

        def bind(key, handler):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(ctx)
            sc.activated.connect(handler)
            return sc

        bind(Qt.Key.Key_Space, self.toggle_playback)
        bind(Qt.Key.Key_Left, lambda: self._step_review_frame(-1))
        bind(Qt.Key.Key_Right, lambda: self._step_review_frame(1))
        bind(Qt.Key.Key_J, lambda: self._select_adjacent_detection(-1))
        bind(Qt.Key.Key_K, lambda: self._select_adjacent_detection(1))

    def _step_review_frame(self, delta):
        """Pause and move the clip by ``delta`` frames (clamped). Only meaningful in
        frame-sequence (MP4) mode, where the slider is scrubbable."""
        if getattr(self, "_playback_mode", None) != "frames":
            return
        self.frame_player.pause()
        self._sync_play_pause_button()
        new_val = min(max(0, self.frame_slider.value() + delta), self.frame_slider.maximum())
        self.frame_slider.setValue(new_val)  # triggers _on_slider_moved -> player.seek

    def _select_adjacent_detection(self, delta):
        """Select the previous/next row in the detection list, which loads that clip via
        the existing itemSelectionChanged wiring."""
        table = getattr(self, "historical_items", None)
        if table is None:
            return
        count = table.rowCount()
        if count == 0:
            return
        cur = table.currentRow()
        if cur < 0:
            cur = 0
        new = min(max(0, cur + delta), count - 1)
        if new != cur:
            table.selectRow(new)

    def setup_playback_controls(self, layout):
        """Play/pause, speed and scrub controls for the detection clip.

        Clips are built from frames sampled every 10-60 source frames (see
        iter_sampled_frames) and written at 10 fps, so they replay tens of times faster
        than real time and loop immediately — too fast to judge a detection. These
        controls let a reviewer stop on a frame and step through it.
        """
        self.playback_controls = QWidget()
        row = QHBoxLayout(self.playback_controls)
        row.setContentsMargins(0, 4, 0, 0)
        row.setSpacing(8)

        self.play_pause_button = QPushButton()
        self.play_pause_button.setToolTip(
            "Play or pause the detection clip (Space)\n"
            "←/→ step a frame · J/K previous/next detection")
        self.play_pause_button.clicked.connect(self.toggle_playback)
        row.addWidget(self.play_pause_button)

        self.speed_label = QLabel("Speed:")
        row.addWidget(self.speed_label)
        # A single button that cycles through PLAYBACK_SPEEDS; its label is the active rate.
        self.speed_cycle_button = QPushButton()
        self.speed_cycle_button.setMaximumWidth(56)
        self.speed_cycle_button.setToolTip("Click to cycle playback speed")
        self.speed_cycle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.speed_cycle_button.clicked.connect(self.cycle_playback_speed)
        row.addWidget(self.speed_cycle_button)

        # Bounding-box overlay prefs. The box (and its confidence label) is drawn live
        # over the raw clip (see FramePlayer), so it can be hidden or recolored without
        # re-encoding anything. Visibility choices persist across sessions. All three
        # (show boxes, show confidence, box color) live behind the gear button added at
        # the right end of this row (see _open_overlay_settings).
        self.show_boxes = self.win.settings_obj.review_show_boxes
        self.show_confidence = self.win.settings_obj.review_show_confidence

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.setMaximum(0)
        self.frame_slider.setToolTip("Scrub through the clip frame by frame")
        # Dragging implies "I want to look at this frame", so stop playback first.
        self.frame_slider.sliderPressed.connect(self.frame_player.pause)
        self.frame_slider.sliderPressed.connect(self._sync_play_pause_button)
        self.frame_slider.valueChanged.connect(self._on_slider_moved)
        row.addWidget(self.frame_slider, 1)

        self.frame_counter_label = QLabel("0 / 0")
        self.frame_counter_label.setMinimumWidth(64)
        # Left-align so the count sits right against the scrubber's end rather than
        # drifting toward the gear button at the row's right edge.
        self.frame_counter_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.frame_counter_label)

        # Overlay display settings live behind this gear button at the right end of the
        # row: show/hide boxes, show/hide confidence, and box color (see
        # _open_overlay_settings). Keeps the playback row uncluttered.
        self.overlay_settings_button = QPushButton()
        self.overlay_settings_button.setIcon(
            colored_svg_icon(resource_path("assets/images/gear-fill.svg"), theme_icon_color()))
        self.overlay_settings_button.setToolTip(
            "Overlay display settings — show boxes, confidence value, and box color")
        self.overlay_settings_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.overlay_settings_button.clicked.connect(self._open_overlay_settings)
        row.addWidget(self.overlay_settings_button)

        layout.addWidget(self.playback_controls)

        self.frame_player.frame_changed.connect(self._on_player_frame_changed)
        self.frame_player.playback_mode_changed.connect(self._on_playback_mode_changed)

        # Apply the saved default speed (0.5x out of the box — 1x is too fast to review).
        self.frame_player.set_speed(self.playback_speed)
        self._check_speed_button(self.playback_speed)
        self._sync_play_pause_button()
        self._on_playback_mode_changed("empty")

    @property
    def playback_speed(self):
        try:
            return self.win.settings_obj.playback_speed
        except (TypeError, ValueError):
            return DEFAULT_PLAYBACK_SPEED

    def set_playback_speed(self, multiplier):
        """Apply and persist a playback rate so it sticks across detections and sessions."""
        self.win.settings_obj.playback_speed = multiplier
        self.frame_player.set_speed(multiplier)

    def cycle_playback_speed(self):
        """Advance to the next configured playback rate, wrapping back to the first."""
        speeds = list(PLAYBACK_SPEEDS)
        try:
            i = speeds.index(self.playback_speed)
        except ValueError:
            i = -1
        nxt = speeds[(i + 1) % len(speeds)]
        self.set_playback_speed(nxt)
        self._check_speed_button(nxt)

    def _check_speed_button(self, multiplier):
        # The cycle button's label reflects the active rate.
        if hasattr(self, "speed_cycle_button"):
            self.speed_cycle_button.setText(f"{multiplier:g}x")

    # --- bounding-box overlay controls -----------------------------------

    def _review_box_color(self):
        """The color to draw review bounding boxes in.

        Same `annotation_color` setting as Accessibility, so the live overlay matches
        the color picked in Settings (and the color burned into exported clips).
        """
        annotation_color, *_ = get_annotation_settings(self.win.settings_obj)
        return QColor(annotation_color[0], annotation_color[1], annotation_color[2])

    def _style_color_swatch(self, button):
        """Paint `button` as a color chip showing the current review box color."""
        c = self._review_box_color()
        button.setStyleSheet(
            f"background-color: rgb({c.red()},{c.green()},{c.blue()}); border: 1px solid #888;")

    def _open_overlay_settings(self):
        """Modal dialog for the box-overlay display prefs (confidence + color).

        Both prefs persist immediately through their existing handlers, so the dialog
        needs no OK/Cancel bookkeeping — Close just dismisses it."""
        dlg = QDialog(self.win)
        dlg.setWindowTitle("Overlay Settings")
        form = QFormLayout(dlg)

        boxes_checkbox = QCheckBox("Show bounding boxes")
        boxes_checkbox.setChecked(self.show_boxes)
        boxes_checkbox.toggled.connect(self._on_show_boxes_toggled)
        form.addRow(boxes_checkbox)

        conf_checkbox = QCheckBox("Show confidence value on the box")
        conf_checkbox.setChecked(self.show_confidence)
        conf_checkbox.toggled.connect(self._on_show_confidence_toggled)
        form.addRow(conf_checkbox)

        color_button = QPushButton()
        color_button.setFixedSize(80, 24)
        color_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._style_color_swatch(color_button)
        color_button.clicked.connect(lambda: self._pick_box_color(color_button))
        form.addRow("Bounding box color:", color_button)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dlg.reject)
        buttons.accepted.connect(dlg.accept)
        form.addRow(buttons)

        dlg.exec()

    def _on_show_boxes_toggled(self, checked):
        self.show_boxes = bool(checked)
        self.win.settings_obj.review_show_boxes = checked
        self.frame_player.set_boxes_visible(self.show_boxes)

    def _on_show_confidence_toggled(self, checked):
        self.show_confidence = bool(checked)
        self.win.settings_obj.review_show_confidence = checked
        self.frame_player.set_confidence_visible(self.show_confidence)

    def _pick_box_color(self, swatch=None):
        color = QColorDialog.getColor(self._review_box_color(), self.win, "Bounding Box Color")
        if color.isValid():
            self.win.settings_obj.set(
                Key.ANNOTATION_COLOR, f"{color.red()},{color.green()},{color.blue()}")
            # Drop the old overlay-only key so it cannot drift from Settings again.
            self.win.settings_obj.remove(Key.REVIEW_BOX_COLOR)
            if swatch is not None:
                self._style_color_swatch(swatch)
            self.frame_player.set_box_color(color)

    def toggle_playback(self):
        self.frame_player.toggle_play_pause()
        self._sync_play_pause_button()

    def _sync_play_pause_button(self):
        playing = self.frame_player.is_playing()
        icon_name = "pause-button-svg.svg" if playing else "play-button-svg.svg"
        self.play_pause_button.setIcon(
            colored_svg_icon(resource_path(f"assets/images/{icon_name}"), theme_icon_color()))
        self.play_pause_button.setText(" Pause" if playing else " Play")
        # Drawing on a playback frame requires it to be paused, so keep the draw-line
        # button's enabled state in sync with play/pause.
        self._update_edit_frame_button()

    def _on_player_frame_changed(self, index, total):
        self.frame_counter_label.setText(f"{index + 1} / {total}")
        if self.frame_slider.maximum() != total - 1:
            self.frame_slider.setMaximum(max(0, total - 1))
        # Guard so echoing the player's position back doesn't re-trigger a seek.
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(index)
        self.frame_slider.blockSignals(False)

    def _on_slider_moved(self, value):
        self.frame_player.seek(value)

    def _on_playback_mode_changed(self, mode):
        """Show play/scrub controls only for backends that can use them.

        "frames" (MP4 clips) supports everything; "movie" (legacy GIFs) supports
        play/pause and speed but not reliable frame seeking; "static"/"empty" (clips
        below playback_min_frames, the mask overlay, no selection) support nothing.

        On the review screen the control strip (and overlay-settings gear) stays
        visible even with no selection so prefs are always reachable. Guided tour
        owns enable/disable while active.
        """
        self._playback_mode = mode
        on_review = (
            hasattr(self.win, "stack_widget")
            and hasattr(self.win, "review_widget")
            and self.win.stack_widget.currentWidget() is self.win.review_widget
        )
        playable = mode in ("frames", "movie")
        scrubbable = mode == "frames"
        # Keep the strip (gear) on review; hide entirely only off-review with no clip.
        self.playback_controls.setVisible(playable or on_review)
        self.play_pause_button.setVisible(playable)
        self.speed_label.setVisible(playable)
        self.speed_cycle_button.setVisible(playable)
        self.frame_slider.setVisible(playable)
        self.frame_slider.setEnabled(scrubbable)
        self.frame_counter_label.setVisible(scrubbable)
        if hasattr(self, "overlay_settings_button") and getattr(self.win, "_guided_tour", None) is None:
            self.overlay_settings_button.setEnabled(True)
        if not scrubbable:
            self.frame_slider.blockSignals(True)
            self.frame_slider.setValue(0)
            self.frame_slider.setMaximum(0)
            self.frame_slider.blockSignals(False)
        self._sync_play_pause_button()
        self._update_edit_frame_button()

    def update_frame_elements(self):
        if not hasattr(self, "frame_player"):
            return

        rect = self.frame_player.content_rect()
        if rect.isNull():
            return

        self.low_confidence_warning.adjustSize()

        # Keep overlays inset inside the displayed video area (not the full widget).
        margin = 7
        btn_y = rect.y() + rect.height() - self.mask_icon.height() - 4
        btn_x = rect.x() + rect.width() - self.mask_icon.width() - margin
        switch_x = btn_x - self.toggle_display_switch.width() - 9
        box_x = switch_x - self.box_icon.width() - 9

        # Clamp so the control strip never leaves the video content rect.
        min_x = rect.x() + margin
        if box_x < min_x:
            shift = min_x - box_x
            box_x += shift
            switch_x += shift
            btn_x += shift

        self.mask_icon.move(btn_x, btn_y)
        self.toggle_display_switch.move(switch_x, btn_y)
        self.box_icon.move(box_x, btn_y)
        self.box_icon.raise_()
        self.toggle_display_switch.raise_()
        self.mask_icon.raise_()

        # Mirror the mask toggle's margins onto the opposite (left) side.
        edit_y = rect.y() + rect.height() - self.edit_frame_button.height() - 4
        edit_x = rect.x() + margin
        self.edit_frame_button.move(edit_x, edit_y)
        self.edit_frame_button.raise_()

        # Position warning to bottom center of video.
        warning_x = rect.x() + (rect.width() - self.low_confidence_warning.width()) // 2
        warning_y = btn_y - self.low_confidence_warning.height() - 4
        warning_x = max(rect.x() + margin, min(warning_x, rect.x() + rect.width() - self.low_confidence_warning.width() - margin))
        warning_y = max(rect.y() + margin, warning_y)
        self.low_confidence_warning.move(warning_x, warning_y)
        self.low_confidence_warning.raise_()

    def _update_edit_frame_button(self):
        """Show the draw-line overlay whenever there's a measurable frame to edit.

        Two sources: the mask overlay (edits the saved best frame) and clip playback
        (edits the frame currently shown). Outside the guided tour the button stays
        enabled whenever it is visible so reviewers can open it without waiting for
        a table re-selection or pause state.
        """
        if not hasattr(self, "edit_frame_button"):
            return
        editing = (
            hasattr(self, "frame_stack")
            and hasattr(self, "frame_editor")
            and self.frame_stack.currentWidget() is self.frame_editor
        )
        mask_showing = bool(getattr(self, "mask_active", False))
        playback_frames = getattr(self, "_playback_mode", None) == "frames"
        on_review = (
            hasattr(self.win, "stack_widget")
            and hasattr(self.win, "review_widget")
            and self.win.stack_widget.currentWidget() is self.win.review_widget
        )
        visible = (mask_showing or playback_frames or on_review) and not editing
        self.edit_frame_button.setVisible(visible)
        if not visible:
            return
        # Guided tour owns enable/disable for its steps — don't override.
        if getattr(self.win, "_guided_tour", None) is not None:
            self.edit_frame_button.raise_()
            return
        self.edit_frame_button.setEnabled(True)
        if playback_frames and not mask_showing and self.frame_player.is_playing():
            self.edit_frame_button.setToolTip(
                "Draw a measurement line on this frame (clip will pause)"
            )
        else:
            self.edit_frame_button.setToolTip("Draw a measurement line on this frame")
        self.edit_frame_button.raise_()

    def _current_frame_image_path(self):
        """Resolve the original frame image path for the currently selected track."""
        row = self.historical_items.currentRow()
        if row < 0:
            return None
        experiment = format_experiment_date(
            self.historical_items.item(row, 0).text(), to_human=False
        )
        video_basename = self.historical_items.item(row, 1).text()
        track_id = self.historical_items.item(row, 2).text()
        frame_path = (
            experiment_store().subdir(experiment, "frames")
            / f"{video_basename}_{track_id}.jpg"
        )
        return str(frame_path) if frame_path.exists() else None

    def _current_experiment_drone_altitude(self):
        """Read the Drone + Altitude the current experiment was processed with, from its CSV,
        so the editor auto-selects the drone whose FOV profile matches the footage (and fills
        altitude). Returns (drone_or_None, altitude_or_None); legacy CSVs without the columns,
        or a non-historical context, return (None, None) so the caller falls back."""
        try:
            row = self.historical_items.currentRow()
            if row < 0:
                return (None, None)
            item = self.historical_items.item(row, 0)
            meta = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
            if not meta:
                return (None, None)
            experiment, _video_name, csv_name, track_id = meta
            return experiment_store().track_drone_altitude(experiment, csv_name, track_id)
        except Exception:
            return (None, None)

    def open_frame_editor(self):
        """Replace the active frame view with the in-place line editor.

        From the mask overlay this edits the saved best frame; during clip playback it
        edits the frame currently shown in the player (captured full-res from memory).
        """
        if self.frame_player.is_playing():
            self.frame_player.pause()
            self._sync_play_pause_button()
        self.frame_editor._update_drone_settings()
        # Seed the editor's drone + altitude so feet resolve without the user re-picking.
        # Current run just processed: use exactly what was selected on the home page (the
        # drone that processed this footage). Historical review: use the drone/altitude that
        # experiment was processed with (persisted in its CSV), falling back to last_drone_type
        # for legacy CSVs.
        if getattr(self, "reviewing_history", False):
            exp_drone, initial_altitude = self._current_experiment_drone_altitude()
            initial_drone = exp_drone or (self.win.settings_obj.last_drone_type or None)
        else:
            initial_drone = (self.win.home_page.drone_select.currentText()
                             or self.win.settings_obj.last_drone_type or None)
            try:
                initial_altitude = float(self.win.home_page.altitude_input.text())
            except (TypeError, ValueError):
                initial_altitude = None

        # Capture (native) resolution = the full-res still frame's size. FOV must be resolved
        # against this, not the on-screen frame, because the review clip is downscaled to
        # <=1080p — a resolution the drone map doesn't list. frames/*.jpg is always native res.
        capture_res = None
        still_path = self._current_frame_image_path()
        if still_path:
            from PyQt6.QtGui import QImageReader
            sz = QImageReader(still_path).size()
            if sz.isValid():
                capture_res = (sz.width(), sz.height())

        if getattr(self, "mask_active", False):
            frame_path = self._current_frame_image_path()
            if not frame_path:
                self._frame_editor_error("Error: No frame available to edit")
                return
            loaded = self.frame_editor.load_image(frame_path, drone_altitude=initial_altitude,
                                                  initial_drone=initial_drone,
                                                  capture_resolution=capture_res)
        else:
            # Playback frame — only reachable while paused (button is disabled otherwise).
            pixmap = self.frame_player.current_frame_pixmap()
            if pixmap is None:
                self._frame_editor_error("Error: No frame available to edit")
                return
            loaded = self.frame_editor.load_pixmap(pixmap, drone_altitude=initial_altitude,
                                                   initial_drone=initial_drone,
                                                   capture_resolution=capture_res)

        if not loaded:
            self._frame_editor_error("Error: Failed to load frame for editing")
            return

        self.frame_stack.setCurrentWidget(self.frame_editor)
        self.edit_frame_button.setVisible(False)

    def _frame_editor_error(self, message):
        dlg = QMessageBox(self.win)
        dlg.setWindowTitle("Alert")
        dlg.setText(message)
        dlg.exec()

    def close_frame_editor(self):
        """Return from the in-place editor to the normal frame/mask view."""
        self.frame_stack.setCurrentWidget(self.frame_player)
        self._update_edit_frame_button()
        self.update_frame_elements()

    def _on_frame_editor_result(self, result):
        """Persist manual line lengths from the frame editor into the track's CSV row."""
        if not result:
            self.close_frame_editor()
            return

        length_px = result.get("length_pixels")
        length_ft = result.get("length_feet")
        if length_px is None:
            self.close_frame_editor()
            return

        row = self.historical_items.currentRow()
        if row < 0:
            self.close_frame_editor()
            return

        meta = self.historical_items.item(row, 0).data(Qt.ItemDataRole.UserRole)
        if not meta:
            self.close_frame_editor()
            return

        experiment, _video_name, csv_name, track_id = meta
        try:
            experiment_store().set_manual_length(experiment, csv_name, track_id,
                                                 length_px, length_ft)

            if length_ft is not None:
                length_item = self.historical_items.item(row, 5)
                if length_item is not None:
                    length_item.setText(f"{float(length_ft):.1f}ft")
                QMessageBox.information(
                    self.win,
                    "Length Saved",
                    f"Length correction saved: {float(length_ft):.1f} ft.",
                )
            else:
                # Pixels were saved but feet couldn't be computed — the editor's drone
                # doesn't have a FOV profile for this frame's resolution, or altitude is blank.
                QMessageBox.warning(
                    self.win,
                    "Pixel Length Saved (no feet)",
                    "Saved the pixel length, but couldn't convert to feet: pick the drone that "
                    "matches this footage and enter an altitude in the editor, then draw again.",
                )
        except Exception as e:
            QMessageBox.warning(
                self.win,
                "Save Failed",
                f"Could not save manual length to CSV:\n{e}",
            )

        self.close_frame_editor()

    def show_historical_gif(self):
        if (
            hasattr(self, "frame_stack")
            and hasattr(self, "frame_editor")
            and self.frame_stack.currentWidget() is self.frame_editor
        ):
            self.close_frame_editor()
        self.gif_active = True
        self.mask_active = False
        self._update_edit_frame_button()
        if self.frame_player.timer.isActive():
            self.frame_player.timer.stop()

        selected = self.historical_items.selectedItems()
        if not selected and self.historical_items.rowCount() == 0:
            self.show_no_detections_message()
            return
        if not selected:
            row = self.current_detection_index
        else:
            # Get the selected row index
            row = self.historical_items.currentRow()
        if row < 0:
            return

        experiment = format_experiment_date(self.historical_items.item(row, 0).text(), to_human=False)  # first column
        video_basename = self.historical_items.item(row, 1).text()  # second column
        track_id = self.historical_items.item(row, 2).text()  # third column
        store = experiment_store()
        gif_dir = store.subdir(experiment, "tracking_gifs")
        
        # Try MP4 first (new format), then fall back to GIF (legacy format)
        mp4_name = f"{video_basename}_{track_id}.mp4"
        mp4_path = gif_dir / mp4_name
        gif_name = f"{video_basename}_{track_id}.gif"
        gif_path = gif_dir / gif_name
        
        frames_dir = store.subdir(experiment, "shark_frames")

        if mp4_path.exists():
            # self.toggle_display_mode_button.setIcon(QIcon(resource_path("assets/images/MdiSharkFin.svg")))
            self.toggle_display_switch.reset_position()
            self.toggle_display_switch.update()
            self.frame_player.set_video(str(mp4_path))
            self._apply_overlay_boxes(frames_dir, video_basename, track_id)
            self.update_frame_elements()
            QTimer.singleShot(0, self.update_frame_elements)
        elif gif_path.exists():
            # self.toggle_display_mode_button.setIcon(QIcon(resource_path("assets/images/MdiSharkFin.svg")))
            self.toggle_display_switch.reset_position()
            self.toggle_display_switch.update()
            self.frame_player.set_gif(str(gif_path))
            self.update_frame_elements()
            QTimer.singleShot(0, self.update_frame_elements)
        else:
            # Try alternative naming (without extension in basename)
            alt_mp4 = gif_dir / f"{Path(video_basename).stem}_{track_id}.mp4"
            alt_gif = gif_dir / f"{Path(video_basename).stem}_{track_id}.gif"
            if alt_mp4.exists():
                self.frame_player.set_video(str(alt_mp4))
                self._apply_overlay_boxes(frames_dir, Path(video_basename).stem, track_id)
                self.update_frame_elements()
                QTimer.singleShot(0, self.update_frame_elements)
            elif alt_gif.exists():
                self.frame_player.set_gif(str(alt_gif))
                self.update_frame_elements()
                QTimer.singleShot(0, self.update_frame_elements)
            else:
                self.frame_player.clear()
                self.frame_player.setText(f"Video not found:\n{mp4_name} or {gif_name}")

    def _read_overlay_annotations(self, track_dir):
        """Return (boxes, longest_index) for a track's frame dir.

        Prefers the YOLO format — frame_<NNNN>.txt (class cx cy w h, normalized) plus
        meta.json (per-frame confidence + length-source index) — and denormalizes the
        coords to native pixels using meta's frame dims. Falls back to the legacy
        boxes.json (full-res pixel coords) so pre-migration experiments still render.
        Each returned box is (x_center, y_center, w, h, conf) in native pixels, or None
        for a frame with no detection. Returns ([], None) if nothing is readable."""
        track_dir = Path(track_dir)
        meta_path = track_dir / "meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                fw, fh = meta.get('frame_width'), meta.get('frame_height')
                boxes = []
                for i, fm in enumerate(meta.get('frames') or []):
                    box = None
                    txt = track_dir / f"frame_{i:04d}.txt"
                    if fw and fh and txt.exists():
                        line = txt.read_text().strip()
                        if line:
                            parts = line.split()
                            if len(parts) >= 5:
                                cx, cy, nw, nh = (float(v) for v in parts[1:5])
                                conf = (fm or {}).get('conf')
                                box = (cx * fw, cy * fh, nw * fw, nh * fh, conf)
                    boxes.append(box)
                return boxes, meta.get('longest_index')
            except Exception as e:
                logger.warning(f"Could not read YOLO overlay in {track_dir}: {e}")

        sidecar = track_dir / "boxes.json"  # legacy format
        if sidecar.exists():
            try:
                data = json.loads(sidecar.read_text())
                boxes = [None if b is None
                         else (b['x'], b['y'], b['w'], b['h'], b.get('conf'))
                         for b in data.get('boxes', [])]
                return boxes, data.get('longest_index')
            except Exception as e:
                logger.warning(f"Could not read box sidecar {sidecar}: {e}")
        return [], None

    def _apply_overlay_boxes(self, frames_dir, video_basename, track_id):
        """Feed a clip's per-frame boxes into the player as a live overlay.

        Reads the YOLO annotation for the track (frame_<NNNN>.txt + meta.json, written by
        encode_track_clips), converting the normalized coords back to native pixels.
        Legacy experiments have a single boxes.json instead — _read_overlay_annotations
        falls back to it so old runs still render."""
        track_dir = Path(frames_dir) / f"{video_basename}_{track_id}"
        boxes, longest_index = self._read_overlay_annotations(track_dir)

        self.frame_player.set_overlay_boxes(boxes, longest_index)

        # Preload the segmentation mask for the length-source frame so the mask toggle can
        # display it in place (keeping the scrubber) rather than as a static image.
        mask_img = None
        try:
            mask_path = Path(frames_dir).parent / "masks" / f"{video_basename}_{track_id}.jpg"
            if mask_path.exists():
                mask_img = cv2.imread(str(mask_path))
        except Exception as e:
            logger.warning(f"Could not read mask for {video_basename}_{track_id}: {e}")
        self.frame_player.set_mask(mask_img, longest_index)

        has = any(b is not None for b in boxes)
        self.frame_player.set_box_color(self._review_box_color())
        self.frame_player.set_boxes_visible(self.show_boxes if has else False)
        self.frame_player.set_confidence_visible(self.show_confidence if has else False)
        # Overlay settings stay enabled even when this track has no boxes — do not
        # gate on selection/box presence. Guided tour owns enable state when active.
        if hasattr(self, "overlay_settings_button") and getattr(self.win, "_guided_tour", None) is None:
            self.overlay_settings_button.setEnabled(True)
