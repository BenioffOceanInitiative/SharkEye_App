"""Confidence, playback, processing device, detection labels and accessibility pages."""
import os
import sys

import cv2
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
                             QPushButton, QLabel, QSizePolicy, QMessageBox, QTableWidget, QTableWidgetItem, QLineEdit, QHeaderView, QColorDialog)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import (QImage, QPixmap, QColor, QDoubleValidator, QIntValidator)

from utility import resource_path, current_device_choice
from theme import colored_svg_icon, theme_icon_color, FLAT_ICON_BUTTON
from sharkeye.config import PLAYBACK_SPEEDS, DEFAULT_PLAYBACK_SPEED
from sharkeye.settings import Key, get_detection_labels, save_detection_labels
from sharkeye.domain.labels import DEFAULT_DETECTION_LABELS
from sharkeye.ui.widgets import TrackingComboBox
from sharkeye.ui.settings.common import settings_action_row


# Accessibility annotation preview. Drawn at PREVIEW_RENDER_* with the user's literal
# cv2 parameters (so a thickness of 2 really is 2 px, as on an exported frame), then
# downscaled to PREVIEW_DISPLAY_* to fit the settings dialog. Rendering at the true
# 2688x1512 export size instead would cost ~37 ms per keystroke — too slow to feel live.
PREVIEW_RENDER_WIDTH, PREVIEW_RENDER_HEIGHT = 640, 360
PREVIEW_DISPLAY_WIDTH, PREVIEW_DISPLAY_HEIGHT = 360, 203


class ConfidencePage(QWidget):
    def __init__(self, settings_obj, parent=None):
        super().__init__(parent)
        self.settings_obj = settings_obj
        self.confidence_threshold = self.settings_obj.get(Key.CONFIDENCE_THRESHOLD)
        self.min_frames = self.settings_obj.get(Key.MIN_FRAMES)

        page_layout = QVBoxLayout(self)
        page_layout.setContentsMargins(10, 10, 10, 10)
        form_layout = QGridLayout()
        form_layout.setVerticalSpacing(6)
        form_layout.setHorizontalSpacing(8)
        form_layout.setColumnStretch(1, 1)

        # Input fields
        self.confidence_input = QLineEdit(self.confidence_threshold)
        self.confidence_input.setValidator(QDoubleValidator(0, 1, 2))

        self.min_frames_input = QLineEdit(str(self.min_frames))
        self.min_frames_input.setValidator(QIntValidator(1, 10000))

        # Buttons
        save_btn = QPushButton("Save")
        reset_btn = QPushButton("Reset to Default")

        save_btn.clicked.connect(self.on_save)
        reset_btn.clicked.connect(self.on_reset)

        # Add widgets
        form_layout.addWidget(QLabel("Enter Confidence Threshold:"), 0, 0)
        form_layout.addWidget(self.confidence_input, 0, 1)
        # Not "Minimum Frames:": Playback Settings has a different setting by that name.
        form_layout.addWidget(QLabel("Minimum frames for a detection:"), 1, 0)
        form_layout.addWidget(self.min_frames_input, 1, 1)
        page_layout.addLayout(form_layout)
        page_layout.addStretch(1)
        page_layout.addLayout(settings_action_row(reset_btn, save_btn))

    def on_save(self):
        conf_text = self.confidence_input.text().strip()
        min_text = self.min_frames_input.text().strip()

        # Validate confidence
        try:
            conf_val = float(conf_text)
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "Please enter a numeric confidence value between 0 and 1.")
            return
        if conf_val < 0 or conf_val > 1:
            QMessageBox.warning(self, "Invalid Range", "Confidence must be between 0 and 1.")
            return

        # Validate min tracks
        try:
            min_val = int(min_text)
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "Please enter an integer for minimum frames for a detection.")
            return
        if min_val < 1:
            QMessageBox.warning(self, "Invalid Range", "Minimum frames for a detection must be >= 1.")
            return

        self.settings_obj.set(Key.CONFIDENCE_THRESHOLD, f"{conf_val:.2f}")
        self.settings_obj.set(Key.MIN_FRAMES, str(min_val))
        QMessageBox.information(self, "Saved", f"Settings saved")

    def on_reset(self):
        for key in (Key.CONFIDENCE_THRESHOLD, Key.MIN_FRAMES):
            self.settings_obj.reset(key)
        self.confidence_input.setText(self.settings_obj.get(Key.CONFIDENCE_THRESHOLD))
        self.min_frames_input.setText(self.settings_obj.get(Key.MIN_FRAMES))
        QMessageBox.information(self, "Reset", "Confidence threshold reset to 0.40 and Minimum frames for a detection reset to 5")


class PlaybackSettingsPage(QWidget):
    def __init__(self, settings_obj, parent=None):
        super().__init__(parent)
        self.settings_obj = settings_obj
        self.playback_min_frames = self.settings_obj.get(Key.PLAYBACK_MIN_FRAMES)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        description = QLabel(
            "Minimum frame count for playback: animations with fewer frames than this value "
            "display a single center frame instead of playing, to avoid jittery playback.\n\n"
            "Default speed is the playback rate the Review screen starts at. Detection clips "
            "are built from sparsely sampled frames, so they replay much faster than real "
            "time — 0.5x gives you longer to judge each detection."
        )
        description.setWordWrap(True)
        layout.addWidget(description)

        form_layout = QGridLayout()
        form_layout.setVerticalSpacing(4)
        form_layout.setHorizontalSpacing(6)

        self.playback_min_frames_input = QLineEdit(str(self.playback_min_frames))
        self.playback_min_frames_input.setValidator(QIntValidator(1, 10000))

        self.playback_speed_combo = TrackingComboBox()
        for multiplier in PLAYBACK_SPEEDS:
            self.playback_speed_combo.addItem(f"{multiplier:g}x", multiplier)
        self._select_speed(self.settings_obj.get(Key.PLAYBACK_SPEED))

        save_btn = QPushButton("Save")
        reset_btn = QPushButton("Reset to Default")
        save_btn.clicked.connect(self.on_save)
        reset_btn.clicked.connect(self.on_reset)

        form_layout.setColumnStretch(1, 1)
        form_layout.addWidget(QLabel("Minimum frames to animate:"), 0, 0)
        form_layout.addWidget(self.playback_min_frames_input, 0, 1)
        form_layout.addWidget(QLabel("Default Speed:"), 1, 0)
        form_layout.addWidget(self.playback_speed_combo, 1, 1)
        layout.addLayout(form_layout)
        layout.addStretch(1)
        layout.addLayout(settings_action_row(reset_btn, save_btn))

    def _select_speed(self, value):
        try:
            speed = float(value)
        except (TypeError, ValueError):
            speed = DEFAULT_PLAYBACK_SPEED
        index = self.playback_speed_combo.findData(speed)
        self.playback_speed_combo.setCurrentIndex(index if index >= 0 else 0)

    def on_save(self):
        text = self.playback_min_frames_input.text().strip()
        try:
            min_val = int(text)
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "Please enter an integer for minimum frames to animate.")
            return
        if min_val < 1:
            QMessageBox.warning(self, "Invalid Range", "Minimum frames to animate must be >= 1.")
            return

        self.settings_obj.playback_min_frames = min_val
        self.settings_obj.playback_speed = self.playback_speed_combo.currentData()
        QMessageBox.information(self, "Saved", "Playback settings saved")

    def on_reset(self):
        for key in (Key.PLAYBACK_MIN_FRAMES, Key.PLAYBACK_SPEED):
            self.settings_obj.reset(key)
        self.playback_min_frames_input.setText(self.settings_obj.get(Key.PLAYBACK_MIN_FRAMES))
        self._select_speed(DEFAULT_PLAYBACK_SPEED)
        QMessageBox.information(
            self, "Reset", f"Playback settings reset (5 frames, {DEFAULT_PLAYBACK_SPEED:g}x)")


class ProcessingDevicePage(QWidget):
    """Settings → Processing Device: Automatic / Apple GPU (MPS) / CPU.

    Stored as QSettings "processing_device" (auto | mps | cpu) and read once per
    launch by utility.get_device_choice(); the SHARKEYE_DEVICE environment variable
    overrides it. Saving "Automatic" also clears the cached Apple GPU check so it runs
    again at the next launch.
    """
    OPTIONS = (("Automatic (recommended)", "auto"),
               ("Apple GPU (MPS)", "mps"),
               ("CPU", "cpu"))

    def __init__(self, settings_obj, parent=None):
        super().__init__(parent)
        self.settings_obj = settings_obj
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        description = QLabel(
            "Which processor runs the detection and measurement models.\n\n"
            "Automatic uses an NVIDIA GPU if there is one. On a Mac it uses the Apple GPU "
            "if it passes a quick check when SharkEye starts, and the CPU otherwise. "
            "CPU always works but is several times slower. Choose CPU if SharkEye quits "
            "unexpectedly while loading or processing.\n\n"
            "Changes take effect the next time SharkEye starts."
        )
        description.setWordWrap(True)
        layout.addWidget(description)

        self.current_label = QLabel()
        self.current_label.setWordWrap(True)
        layout.addWidget(self.current_label)

        row = QHBoxLayout()
        row.addWidget(QLabel("Processing device:"))
        self.combo = TrackingComboBox()
        for text, value in self.OPTIONS:
            if value == "mps" and sys.platform != "darwin":
                continue
            self.combo.addItem(text, value)
        saved = self.settings_obj.processing_device
        index = self.combo.findData(saved)
        self.combo.setCurrentIndex(index if index >= 0 else 0)
        row.addWidget(self.combo, 1)
        layout.addLayout(row)
        save_btn = QPushButton("Save")
        save_btn.clicked.connect(self.on_save)
        layout.addStretch(1)
        layout.addLayout(settings_action_row(save_btn))
        self.refresh_current()

    def refresh_current(self):
        choice = current_device_choice()
        # The only place the device and the reason are shown (the main window's
        # status-bar "Device:" label was removed on 2026-12-24).
        text = (f"In use now: {choice.label}\nWhy: {choice.reason}" if choice
                else "In use now: not decided yet (models are still loading).")
        if os.environ.get("SHARKEYE_DEVICE", "").strip().lower() not in ("", "auto"):
            text += (f"\nThe SHARKEYE_DEVICE environment variable is set to "
                     f"'{os.environ['SHARKEYE_DEVICE']}' and overrides this setting.")
        self.current_label.setText(text)

    def on_save(self):
        value = self.combo.currentData()
        self.settings_obj.processing_device = value
        if value == "auto":
            self.settings_obj.remove(Key.MPS_PROBE_RESULT)  # check the Apple GPU again
        self.settings_obj.sync()
        QMessageBox.information(self, "Saved",
                                "Processing device saved. It takes effect the next time "
                                "SharkEye starts.")


class DetectionLabelsPage(QWidget):
    labels_updated = pyqtSignal()

    def __init__(self, settings_obj, parent=None):
        super().__init__(parent)
        self.settings_obj = settings_obj

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        layout.addWidget(QLabel("Available Labels"))

        self.label_table = QTableWidget()
        self.label_table.setShowGrid(False)
        self.label_table.verticalHeader().setVisible(False)
        self.label_table.horizontalHeader().setVisible(False)
        self.label_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.label_table.setColumnCount(2)
        self.label_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.label_table.setMinimumHeight(200)
        layout.addWidget(self.label_table, 1)

        add_row = QHBoxLayout()
        self.new_label_input = QLineEdit()
        self.new_label_input.setPlaceholderText("New label name")
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self.add_label)
        self.new_label_input.returnPressed.connect(self.add_label)
        add_row.addWidget(self.new_label_input)
        add_row.addWidget(add_btn)
        layout.addLayout(add_row)

        reset_btn = QPushButton("Reset to Default")
        reset_btn.clicked.connect(self.reset_to_default)
        layout.addLayout(settings_action_row(reset_btn))

        self.refresh_list()

    def refresh_list(self):
        self.label_table.setRowCount(0)
        for label in get_detection_labels(self.settings_obj):
            self._append_label_row(label)
        self.label_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.label_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)

    def _append_label_row(self, label):
        row_position = self.label_table.rowCount()
        self.label_table.insertRow(row_position)

        item = QTableWidgetItem(label)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        self.label_table.setItem(row_position, 0, item)

        delete_btn = QPushButton("")
        # x-lg.svg is fill="currentColor", which QSvgRenderer resolves to black — tint it
        # so the glyph stays visible in dark mode.
        delete_btn.setIcon(colored_svg_icon(resource_path("assets/images/x-lg.svg"), theme_icon_color()))
        delete_btn.setStyleSheet(FLAT_ICON_BUTTON)
        delete_btn.clicked.connect(self.delete_label_row)
        self.label_table.setCellWidget(row_position, 1, delete_btn)

    def delete_label_row(self):
        button = self.sender()
        if not button:
            return
        index = self.label_table.indexAt(button.pos())
        row = index.row()
        if row < 0:
            return

        labels = get_detection_labels(self.settings_obj)
        if len(labels) <= 1:
            QMessageBox.warning(self, "Cannot Delete", "At least one label must remain.")
            return

        item = self.label_table.item(row, 0)
        if item is None:
            return
        label = item.text()
        if label in labels:
            labels.remove(label)
            save_detection_labels(self.settings_obj, labels)
        self.label_table.removeRow(row)
        self.labels_updated.emit()

    def add_label(self):
        name = self.new_label_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Invalid Input", "Enter a label name.")
            return
        labels = get_detection_labels(self.settings_obj)
        if name in labels:
            QMessageBox.warning(self, "Duplicate", f'"{name}" is already in the list.')
            return
        labels.append(name)
        save_detection_labels(self.settings_obj, labels)
        self.new_label_input.clear()
        self._append_label_row(name)
        self.label_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.label_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.labels_updated.emit()

    def reset_to_default(self):
        reply = QMessageBox.question(
            self,
            "Reset Detection Labels",
            "Reset all detection labels to the defaults? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        save_detection_labels(self.settings_obj, list(DEFAULT_DETECTION_LABELS))
        self.refresh_list()
        self.labels_updated.emit()
        QMessageBox.information(self, "Reset", "Detection labels reset to defaults.")


class AccessibilityPage(QWidget):
    """Page containing accessibility settings for bounding box and text display"""
    def __init__(self, settings_obj, parent=None):
        super().__init__(parent)
        self.settings_obj = settings_obj
        
        # Load current settings or use defaults
        self.annotation_color = self.settings_obj.annotation_color
        self.box_thickness = self.settings_obj.box_thickness
        self.text_thickness = self.settings_obj.text_thickness
        self.text_scale = self.settings_obj.text_scale

        page_layout = QVBoxLayout(self)
        page_layout.setContentsMargins(10, 10, 10, 10)
        outer_layout = QHBoxLayout()
        outer_layout.setSpacing(16)
        page_layout.addLayout(outer_layout)

        form_layout = QGridLayout()
        form_layout.setVerticalSpacing(10)
        form_layout.setHorizontalSpacing(6)
        form_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Color picker for annotation color
        color_label = QLabel("Annotation Color (RGB):")
        self.color_button = QPushButton()
        self.color_button.setFixedHeight(30)
        self.color_button.setMinimumWidth(80)
        self.update_color_button()
        self.color_button.clicked.connect(self.pick_color)
        form_layout.addWidget(color_label, 0, 0)
        form_layout.addWidget(self.color_button, 0, 1)

        # Box thickness
        box_thickness_label = QLabel("Box Thickness:")
        self.box_thickness_input = QLineEdit(str(self.box_thickness))
        self.box_thickness_input.setValidator(QIntValidator(1, 20))
        form_layout.addWidget(box_thickness_label, 1, 0)
        form_layout.addWidget(self.box_thickness_input, 1, 1)

        # Text thickness
        text_thickness_label = QLabel("Text Thickness:")
        self.text_thickness_input = QLineEdit(str(self.text_thickness))
        self.text_thickness_input.setValidator(QIntValidator(1, 20))
        form_layout.addWidget(text_thickness_label, 2, 0)
        form_layout.addWidget(self.text_thickness_input, 2, 1)

        # Text scale
        text_scale_label = QLabel("Text Scale:")
        self.text_scale_input = QLineEdit(str(self.text_scale))
        self.text_scale_input.setValidator(QDoubleValidator(0.1, 10.0, 1))
        form_layout.addWidget(text_scale_label, 3, 0)
        form_layout.addWidget(self.text_scale_input, 3, 1)

        # Buttons
        save_btn = QPushButton("Save")
        reset_btn = QPushButton("Reset to Default")

        save_btn.clicked.connect(self.on_save)
        reset_btn.clicked.connect(self.on_reset)

        form_layout.setColumnStretch(1, 1)
        outer_layout.addLayout(form_layout, 1)

        # Live preview so the numeric fields stop being a guessing game — it is drawn
        # with the same cv2 calls the clip exporter uses, so what you see here is what
        # lands on the exported frames.
        preview_column = QVBoxLayout()
        preview_column.setSpacing(4)
        preview_column.setAlignment(Qt.AlignmentFlag.AlignTop)
        preview_caption = QLabel("Preview")
        preview_column.addWidget(preview_caption)
        self.preview_label = QLabel()
        self.preview_label.setFixedSize(PREVIEW_DISPLAY_WIDTH, PREVIEW_DISPLAY_HEIGHT)
        preview_column.addWidget(self.preview_label)
        outer_layout.addLayout(preview_column)

        # Preview tracks the *unsaved* field values, so the effect is visible while typing.
        self.box_thickness_input.textChanged.connect(self.update_preview)
        self.text_thickness_input.textChanged.connect(self.update_preview)
        self.text_scale_input.textChanged.connect(self.update_preview)
        self.update_preview()

        page_layout.addStretch(1)
        page_layout.addLayout(settings_action_row(reset_btn, save_btn))

    def _current_preview_values(self):
        """Read the live field values, falling back to the last saved ones while a field
        is mid-edit (empty or out of range)."""
        def as_int(text, fallback, low, high):
            try:
                value = int(text.strip())
            except (AttributeError, ValueError):
                return fallback
            return value if low <= value <= high else fallback

        try:
            scale = float(self.text_scale_input.text().strip())
            if not 0.1 <= scale <= 10.0:
                scale = self.text_scale
        except (AttributeError, ValueError):
            scale = self.text_scale

        return (as_int(self.box_thickness_input.text(), self.box_thickness, 1, 20),
                as_int(self.text_thickness_input.text(), self.text_thickness, 1, 20),
                scale)

    def update_preview(self):
        """Redraw the annotation sample with the currently entered values."""
        box_thickness, text_thickness, text_scale = self._current_preview_values()
        image = render_annotation_preview(
            self.annotation_color, box_thickness, text_thickness, text_scale)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width, _ = rgb.shape
        q_image = QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888)
        self.preview_label.setPixmap(QPixmap.fromImage(q_image.copy()))

    def update_color_button(self):
        """Update the color button to show the current color"""
        color = QColor(self.annotation_color[0], self.annotation_color[1], self.annotation_color[2])
        self.color_button.setStyleSheet(f"background-color: rgb({self.annotation_color[0]}, {self.annotation_color[1]}, {self.annotation_color[2]});")

    def pick_color(self):
        """Open color picker dialog"""
        current_color = QColor(self.annotation_color[0], self.annotation_color[1], self.annotation_color[2])
        color = QColorDialog.getColor(current_color, self, "Select Annotation Color")
        if color.isValid():
            self.annotation_color = (color.red(), color.green(), color.blue())
            self.update_color_button()
            self.update_preview()

    def on_save(self):
        """Save accessibility settings"""
        # Validate box thickness
        try:
            box_thick = int(self.box_thickness_input.text().strip())
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "Please enter an integer for Box Thickness.")
            return
        if box_thick < 1 or box_thick > 20:
            QMessageBox.warning(self, "Invalid Range", "Box Thickness must be between 1 and 20.")
            return

        # Validate text thickness
        try:
            text_thick = int(self.text_thickness_input.text().strip())
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "Please enter an integer for Text Thickness.")
            return
        if text_thick < 1 or text_thick > 20:
            QMessageBox.warning(self, "Invalid Range", "Text Thickness must be between 1 and 20.")
            return

        # Validate text scale
        try:
            text_scale_val = float(self.text_scale_input.text().strip())
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "Please enter a number for Text Scale.")
            return
        if text_scale_val < 0.1 or text_scale_val > 10.0:
            QMessageBox.warning(self, "Invalid Range", "Text Scale must be between 0.1 and 10.0.")
            return

        # Save settings
        color_str = f"{self.annotation_color[0]},{self.annotation_color[1]},{self.annotation_color[2]}"
        self.settings_obj.set(Key.ANNOTATION_COLOR, color_str)
        self.settings_obj.remove(Key.REVIEW_BOX_COLOR)
        self.settings_obj.set(Key.BOX_THICKNESS, str(box_thick))
        self.settings_obj.set(Key.TEXT_THICKNESS, str(text_thick))
        self.settings_obj.set(Key.TEXT_SCALE, str(text_scale_val))
        
        self.box_thickness = box_thick
        self.text_thickness = text_thick
        self.text_scale = text_scale_val
        
        QMessageBox.information(self, "Saved", "Accessibility settings saved successfully.")

    def on_reset(self):
        """Reset to default values"""
        default_color = (255, 96, 31)  # Neon orange
        self.annotation_color = default_color
        self.box_thickness = 2
        self.text_thickness = 2
        self.text_scale = 2.0
        
        self.update_color_button()
        self.box_thickness_input.setText("2")
        self.text_thickness_input.setText("2")
        self.text_scale_input.setText("2.0")
        self.update_preview()

        QMessageBox.information(self, "Reset", "Accessibility settings reset to defaults.")


def render_annotation_preview(annotation_color, box_thickness, text_thickness, text_scale):
    """Draw a sample detection box for the Accessibility settings preview.

    Deliberately uses the same cv2.rectangle / cv2.putText calls (and the same RGB->BGR
    flip) as encode_track_clips, so the preview is a faithful rendering of what will be
    burned into the exported clips rather than an approximation.
    """
    # Muted ocean backdrop so the annotation color is judged against something
    # representative rather than flat white.
    gradient = np.linspace(0, 1, PREVIEW_RENDER_HEIGHT, dtype=np.float32).reshape(-1, 1)
    base = np.array([110, 84, 46], dtype=np.float32)
    image = np.repeat((base + gradient * np.array([28, 22, 16], dtype=np.float32))[:, None, :],
                      PREVIEW_RENDER_WIDTH, axis=1).astype(np.uint8)

    annotation_color_bgr = (annotation_color[2], annotation_color[1], annotation_color[0])
    # Box sits low-left so a large text scale has room to render before it clips —
    # clipping here is a genuine signal that the label is oversized.
    x1, y1, x2, y2 = 40, 150, 380, 290
    cv2.rectangle(image, (x1, y1), (x2, y2), annotation_color_bgr, box_thickness)
    cv2.putText(image, "Shark: 0.87", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, text_scale, annotation_color_bgr, text_thickness)
    return cv2.resize(image, (PREVIEW_DISPLAY_WIDTH, PREVIEW_DISPLAY_HEIGHT),
                      interpolation=cv2.INTER_AREA)
