"""SettingsDialog: the page list + stacked pages."""

from PyQt6.QtWidgets import (QApplication, QHBoxLayout, QListWidget, QStackedWidget, QDialog,
                             QScrollArea)
from PyQt6.QtCore import pyqtSignal, QRect


from sharkeye.ui.settings.drones import DroneSettingsPage
from sharkeye.ui.settings.experiments import HistoricalExperimentsPage, CloudUploadPage
from sharkeye.ui.settings.pages import (ConfidencePage, PlaybackSettingsPage, ProcessingDevicePage,
                                        DetectionLabelsPage, AccessibilityPage)


class SettingsDialog(QDialog):
    settings_updated = pyqtSignal()

    def __init__(self, settings_obj, parent=None):
        # Parented, so it opens centred over the main window, is modal to it and has
        # no taskbar entry of its own (was parentless at a fixed 100,100; audit A6).
        super().__init__(parent)
        self.setWindowTitle("Settings")
        screen = (parent.screen() if parent is not None else None) or QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else QRect(0, 0, 800, 500)
        self.setMinimumSize(560, 360)
        self.resize(min(860, avail.width() - 40), min(540, avail.height() - 40))
        self.settings_obj = settings_obj
        
        main_layout = QHBoxLayout(self)

        # Left: category list
        self.category_list = QListWidget()
        self.category_list.addItem("Drone Settings")
        self.category_list.addItem("Past Experiments")
        self.category_list.addItem("Confidence Threshold")
        self.category_list.addItem("Detection Labels")
        self.category_list.addItem("Cloud Features")
        self.category_list.addItem("Accessibility")
        self.category_list.addItem("Playback Settings")
        self.category_list.addItem("Processing Device")
        self.category_list.setFixedWidth(170)
        # Rows as tall as the rest of the app's lists (were ~15 px).
        self.category_list.setStyleSheet("QListWidget::item { padding: 6px 4px; }")
        self.category_list.currentRowChanged.connect(self.switch_category)
        main_layout.addWidget(self.category_list)

        # Right: stacked settings pages
        self.pages = QStackedWidget()
        self.drone_settings_page = DroneSettingsPage(self.settings_obj, self)
        self.historical_settings_page = HistoricalExperimentsPage()
        self.confidence_settings_page = ConfidencePage(self.settings_obj)
        self.detection_labels_page = DetectionLabelsPage(self.settings_obj)
        self.cloud_feature_page = CloudUploadPage(self.settings_obj)
        self.accessibility_page = AccessibilityPage(self.settings_obj)
        self.playback_settings_page = PlaybackSettingsPage(self.settings_obj)
        self.processing_device_page = ProcessingDevicePage(self.settings_obj)
        self.page_widgets = [
            self.drone_settings_page,
            self.historical_settings_page,
            self.confidence_settings_page,
            self.detection_labels_page,
            self.cloud_feature_page,
            self.accessibility_page,
            self.playback_settings_page,
            self.processing_device_page,
        ]
        # Each page scrolls instead of being squeezed when the dialog is small or the
        # system font is large (audit A10).
        for page in self.page_widgets:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll.setWidget(page)
            self.pages.addWidget(scroll)

        main_layout.addWidget(self.pages)
        self.setLayout(main_layout)

        self.category_list.setCurrentRow(0)

    def switch_category(self, index):
        self.pages.setCurrentIndex(index)
        page = self.page_widgets[index] if 0 <= index < len(self.page_widgets) else None
        if page in (self.cloud_feature_page, self.historical_settings_page):
            page.populate_experiment_table()

    def closeEvent(self, event):
        self.drone_settings_page.save_settings()
        self.settings_updated.emit()  # 🚀 Notify parent to refresh drone list
        super().closeEvent(event)
