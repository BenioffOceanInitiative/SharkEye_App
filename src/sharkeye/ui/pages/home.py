"""Home screen: the video queue, the run inputs and the Process button (refactor step 8)."""
import json
import os

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QDoubleValidator, QPainter, QPalette
from PyQt6.QtWidgets import (QDialog, QFileDialog, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
                             QLineEdit, QListWidget, QMessageBox, QPushButton, QSizePolicy,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from log_config import get_logger
from theme import FLAT_ICON_BUTTON, colored_svg_icon, theme_icon_color
from utility import resource_path

from sharkeye.domain.drones import add_drone_to_settings, parse_resolution_key
from sharkeye.settings import Key
from sharkeye.ui.settings.drones import NewDroneDialog
from sharkeye.ui.widgets import TrackingComboBox

logger = get_logger("sharkeye.app")

# Trailing entry in the home screen's drone dropdown that opens the Add New Drone dialog.
ADD_DRONE_ITEM_TEXT = "➕ Add New Drone…"
ADD_DRONE_SENTINEL = "__add_drone__"


class VideoQueueTable(QTableWidget):
    """The Home video queue: a QTableWidget that shows a hint while it is empty."""

    EMPTY_HINT = "No videos yet.\nClick Select Video(s) to add drone footage."

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.rowCount() == 0:
            painter = QPainter(self.viewport())
            painter.setPen(self.palette().color(QPalette.ColorRole.PlaceholderText))
            painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, self.EMPTY_HINT)
            painter.end()


# Accent for the one primary action on a screen (Home: Process Videos). Palette-relative,
# so it follows the light/dark theme and the OS accent colour.
PRIMARY_BUTTON = (
    "QPushButton#primaryAction { background: palette(highlight); color: palette(highlighted-text);"
    " border: none; border-radius: 5px; padding: 6px 16px; font-weight: 600; }"
    "QPushButton#primaryAction:disabled { background: palette(button); color: palette(mid);"
    " border: 1px solid palette(mid); }"
)


class DraggableListWidget(QListWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)

    def dropEvent(self, event):
        super().dropEvent(event)
        self.updateInternalOrder()

    def updateInternalOrder(self):
        # This method will be implemented in the MainWindow class
        pass


class HomePage(QWidget):
    """The Home screen. Built by ``setup_home_page``; ``win`` is the MainWindow.

    Emits ``process_requested`` when Process Videos is clicked (the shell connects it
    to the processing controller).
    """
    process_requested = pyqtSignal()

    def __init__(self, win):
        super().__init__()
        self.win = win

    
    def update_available_drones(self, select_drone=None):
        value = self.win.settings_obj.stored(Key.DRONE_SETTINGS)
        if not value:
            return  # No drones saved yet

        try:
            drone_data = json.loads(value)
            drone_names = list(drone_data.keys())
        except (json.JSONDecodeError, TypeError):
            drone_names = []

        self.drone_select.clear()
        self.drone_select.addItems(drone_names)

        # Trailing shortcut into the Add New Drone dialog, so users don't have to dig
        # through Settings just to register the drone they're about to process with.
        self.drone_select.addItem(ADD_DRONE_ITEM_TEXT)
        self.drone_select.setItemData(
            self.drone_select.count() - 1, ADD_DRONE_SENTINEL, Qt.ItemDataRole.UserRole
        )

        # Never restore onto the sentinel — findText only matches real drone names.
        preferred = select_drone or self.win.settings_obj.last_drone_type
        if preferred:
            idx = self.drone_select.findText(str(preferred))
            if idx >= 0:
                self.drone_select.setCurrentIndex(idx)

    def on_drone_selected(self, index):
        """Handle the trailing "Add New Drone…" entry in the drone dropdown.

        Wired to `activated` (user-initiated only) rather than `currentIndexChanged`, so
        repopulating the combo programmatically can never pop the dialog.
        """
        if self.drone_select.itemData(index, Qt.ItemDataRole.UserRole) != ADD_DRONE_SENTINEL:
            self._last_drone_index = index
            return

        dialog = NewDroneDialog(self.win)
        added_name = None
        if dialog.exec() == QDialog.DialogCode.Accepted:
            drone_name, width, height, fov_input = dialog.get_inputs()
            error = add_drone_to_settings(self.win.settings_obj, drone_name, width, height, fov_input)
            if error:
                QMessageBox.warning(self.win, "Invalid Input", error)
            else:
                added_name = drone_name.strip()

        if added_name:
            self.update_available_drones(select_drone=added_name)
        else:
            # Cancelled or rejected: fall back to whatever was selected before.
            self.drone_select.setCurrentIndex(min(getattr(self, "_last_drone_index", 0),
                                                  max(self.drone_select.count() - 2, 0)))
        self._last_drone_index = self.drone_select.currentIndex()

    # Widest the Home form grows; beyond this the column stays centred (audit A3).
    HOME_MAX_CONTENT_WIDTH = 860

    def setup_home_page(self):
        # A centred column with a maximum width: on a wide window the inputs no longer
        # stretch to 1800+ px and the video list, not empty space, takes the height.
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 12, 0, 0)
        column = QWidget()
        column.setMaximumWidth(self.HOME_MAX_CONTENT_WIDTH)
        column.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        outer.addStretch(1)
        outer.addWidget(column, 100)
        outer.addStretch(1)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)

        # Select Video(s) and Remove All side by side
        select_row = QHBoxLayout()
        self.select_videos_button = QPushButton("Select Video(s)")
        self.select_videos_button.clicked.connect(self.select_videos)
        select_row.addWidget(self.select_videos_button, 1)

        self.remove_all_button = QPushButton("Remove All Videos")
        self.remove_all_button.clicked.connect(self.remove_all_videos)
        self.remove_all_button.setEnabled(False)  # Initially disabled
        self.remove_all_button.setVisible(False)  # Only shown once videos are selected
        select_row.addWidget(self.remove_all_button)
        layout.addLayout(select_row)

        self.video_list = VideoQueueTable()
        self.video_list.setShowGrid(False)
        self.video_list.verticalHeader().setVisible(False)
        self.video_list.horizontalHeader().setVisible(False)
        self.video_list.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.video_list.setMinimumHeight(120)
        
        # Set table headers
        self.video_list.setColumnCount(2)
        
        self.video_list.updateInternalOrder = self.update_video_order
        # The list takes the free height (was capped at 250 px with a stretch below it).
        layout.addWidget(self.video_list, 1)

        # Drone Dropdown
        form_layout = QGridLayout()
        form_layout.setColumnStretch(1, 1)

        form_layout.addWidget(QLabel("Select Drone Model:"), 0, 0)
        self.drone_select = TrackingComboBox()
        self.update_available_drones()
        self._last_drone_index = self.drone_select.currentIndex()
        self.drone_select.activated.connect(self.on_drone_selected)
        self.drone_select.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        form_layout.addWidget(self.drone_select, 0, 1)

        # Altitude Entry
        form_layout.addWidget(QLabel("Enter Drone Altitude (m):"), 1, 0)
        self.altitude_input = QLineEdit('40')
        self.altitude_input.setValidator(QDoubleValidator(0, 999, 2))
        self.altitude_input.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        
        form_layout.addWidget(self.altitude_input, 1, 1)

        # Flight Location
        form_layout.addWidget(QLabel("Enter Flight Location:"), 2, 0)
        last_flight_location = self.win.settings_obj.last_flight_location
        self.flight_location_input = QLineEdit(last_flight_location) 
        self.flight_location_input.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        
        form_layout.addWidget(self.flight_location_input, 2, 1)

        layout.addSpacing(8)
        layout.addLayout(form_layout)
        layout.addSpacing(8)

        # Process Videos: the screen's main action, so it is the default, accented button.
        self.process_button = QPushButton("Process Videos")
        self.process_button.setObjectName("primaryAction")
        self.process_button.setStyleSheet(PRIMARY_BUTTON)
        self.process_button.setDefault(True)
        self.process_button.setMinimumHeight(36)
        self.process_button.clicked.connect(self.process_requested)
        self.process_button.setEnabled(False)  # Initially disabled
        layout.addWidget(self.process_button)
        
    def get_valid_resolutions_for_drone(self, drone_name):
        value = self.win.settings_obj.stored(Key.DRONE_SETTINGS)
        if not value:
            return []

        try:
            drone_data = json.loads(value)
            if drone_name in drone_data and "Resolution" in drone_data[drone_name]:
                return [parse_resolution_key(res) for res in drone_data[drone_name]["Resolution"].keys()]
        except Exception as e:
            logger.error(f"Error loading drone resolutions: {e}")
            return []
        
        return []

    def update_remove_buttons(self):
        has_any_items = self.video_list.rowCount() > 0
        # "Remove All Videos" is meaningless with an empty list, so hide it outright
        # rather than leaving a disabled button sitting there.
        self.remove_all_button.setVisible(has_any_items)
        self.remove_all_button.setEnabled(has_any_items and not self.win.processing.is_processing)
        self.process_button.setEnabled(has_any_items and not self.win.processing.is_processing)

    def select_videos(self):
        file_dialog = QFileDialog()
        video_files, _ = file_dialog.getOpenFileNames(self.win, "Select Video Files", "", "Video Files (*.mp4 *.avi *.mov)")
        self.add_video_paths(video_files)

    def add_video_paths(self, video_files):
        """Add one or more video file paths to the queue table, skipping duplicates.

        Shared by the QFileDialog flow (`select_videos`) and any programmatic caller
        (e.g. the headless automation harness), so injecting videos never has to poke
        at the QTableWidget internals directly.
        """
        # Get the current list of file paths in the table
        current_files = set()
        for row in range(self.video_list.rowCount()):
            item = self.video_list.item(row, 0)
            if item:
                current_files.add(item.data(Qt.ItemDataRole.UserRole))

        for file_path in video_files:
            if file_path not in current_files:
                file_name = os.path.basename(file_path)
                row_position = self.video_list.rowCount()
                self.video_list.insertRow(row_position)

                # First column: filename
                item = QTableWidgetItem(file_name)
                item.setData(Qt.ItemDataRole.UserRole, file_path)
                self.video_list.setItem(row_position, 0, item)
                # Stretch the video column to fill available space
                self.video_list.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
                self.video_list.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
                # Second column: delete button
                delete_btn = QPushButton("")
                # x-lg.svg is fill="currentColor", which QSvgRenderer resolves to black — tint it
                # so the glyph stays visible in dark mode.
                delete_btn.setIcon(colored_svg_icon(resource_path("assets/images/x-lg.svg"), theme_icon_color()))
                delete_btn.setStyleSheet(FLAT_ICON_BUTTON)
                def delete_row():
                    button = self.sender()
                    if not button:
                        return
                    # Find the row by identity rather than indexAt(button.pos()): the
                    # cell-widget position can resolve to a neighbouring row.
                    for row in range(self.video_list.rowCount()):
                        if self.video_list.cellWidget(row, 1) is button:
                            self.video_list.removeRow(row)
                            break
                    self.update_remove_buttons()

                delete_btn.clicked.connect(delete_row)
                self.video_list.setCellWidget(row_position, 1, delete_btn)
        self.update_remove_buttons()

    def remove_all_videos(self):
        self.clear_queue()
        # self.video_list.setHorizontalHeaderLabels(["Video",  ""])
        self.update_remove_buttons()

    def update_video_order(self):
        # Update the internal order of videos after drag and drop
        self.win.processing.video_queue = self.queued_video_paths()

    # --- API for the shell and the processing controller ---------------------------

    def set_inputs_enabled(self, enabled):
        """Lock (while a batch runs) or unlock the queue and the run inputs. Remove All
        and Process are re-derived from the list by ``update_remove_buttons``."""
        self.video_list.setEnabled(enabled)
        self.select_videos_button.setEnabled(enabled)
        self.drone_select.setEnabled(enabled)
        self.altitude_input.setEnabled(enabled)
        self.flight_location_input.setEnabled(enabled)

    def queued_video_paths(self):
        """Full paths of the queued videos, in list order."""
        return [self.video_list.item(i, 0).data(Qt.ItemDataRole.UserRole)
                for i in range(self.video_list.rowCount())]

    def reset(self):
        """Back to Home after a run: empty queue, inputs unlocked, Process relabelled."""
        self.process_button.setText("Process Videos")
        self.clear_queue()
        self.set_inputs_enabled(True)
        self.update_remove_buttons()  # list is now empty: hides Remove All, disables Process

    def clear_queue(self):
        """Empty the video list (the buttons are not touched)."""
        self.video_list.clear()
        self.video_list.setRowCount(0)
