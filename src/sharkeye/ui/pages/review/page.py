"""Review screen (refactor step 8): ReviewPage = the table + playback + history parts.

``ReviewPage`` is one QWidget whose methods are split by concern across this package:
``table.ReviewTableMixin`` (detection/label tables, edit mode, saving and upload),
``playback.PlaybackMixin`` (the clip player, overlays, speed, frame editor) and
``history.HistoryMixin`` (the experiment dropdown, history rows and notes).
"""
from PyQt6.QtCore import QByteArray, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtSvgWidgets import QSvgWidget
from PyQt6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QLayout, QMessageBox, QPushButton,
                             QSizePolicy, QSplitter, QStackedWidget, QTableWidget, QVBoxLayout,
                             QWidget)

import review_status as rs
from frame_line_editor import FrameLineEditorWidget
from theme import (FLAT_ICON_BUTTON, colored_svg_icon, colored_svg_icon_fit, theme_icon_color,
                   warning_text_color)
from utility import resource_path

from sharkeye.ui.frame_player import FramePlayer
from sharkeye.ui.widgets import SwitchControl, TrackingComboBox
from sharkeye.ui.pages.review.history import HistoryMixin
from sharkeye.ui.pages.review.playback import PlaybackMixin
from sharkeye.ui.pages.review.table import ReviewTableMixin
from sharkeye.ui.pages.review.tree import ReviewTrackTree


class ReviewPage(ReviewTableMixin, PlaybackMixin, HistoryMixin, QWidget):
    """The Review screen. Built by ``setup_review_widget``; ``win`` is the MainWindow."""

    def __init__(self, win):
        super().__init__()
        self.win = win

    def _init_review_state(self):
        self.sorted_tracks = []
        self.current_detection_index = 0
        self.reviewing_history = False
        self.confirming_detections = False
        self.edit_mode = False
        self.historical_label_changes = {}  # key: (experiment, video_name, csv_name, track_id) -> new_label
        self.experiments = []
        self._collapsed_videos = set()  # (experiment, video path) the reviewer collapsed
        self.gif_active = False
        self.mask_active = False
        self.low_confidence_threshold = .65

    def setup_review_widget(self):
        layout = QVBoxLayout(self)

        self.review_select_widget = QWidget()
        review_select_row = QHBoxLayout(self.review_select_widget)
        review_select_row.setContentsMargins(0, 0, 0, 0)
        review_select_row.setSpacing(6)
        
        self.review_dropdown = TrackingComboBox()
        self.review_dropdown.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.review_dropdown.setMinimumContentsLength(35)
        self.review_dropdown.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        review_select_row.addWidget(self.review_dropdown, 1)
        layout.addWidget(self.review_select_widget)
        self.review_select_widget.hide()

        self.experiment_note_button = QPushButton()
        self.experiment_note_button.setIcon(colored_svg_icon(
            resource_path("assets/images/pencil-fill.svg"),
            theme_icon_color(),
        ))
        self.experiment_note_button.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.experiment_note_button.setStyleSheet("QPushButton { border: none; background: transparent; }")
        self.experiment_note_button.setToolTip("Add or edit experiment note")
        self.experiment_note_button.clicked.connect(self.edit_experiment_note)
        review_select_row.addWidget(self.experiment_note_button)


        
        # Frame player / in-place frame editor share one stack slot so Edit Frame
        # can replace the active mask view without opening a separate window.
        self.frame_stack = QStackedWidget()
        self.frame_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # 480x270 (16:9) instead of 720x405, so Review fits a 768 px-high laptop (audit A1).
        self.frame_stack.setMinimumSize(480, 270)

        self.frame_player = FramePlayer(self.win.settings_obj)
        self.frame_player.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Match ZoomableFrameView: fill the stack; image is KeepAspectRatio-centered inside.
        self.frame_player.setMinimumSize(0, 0)
        self.frame_player.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.frame_stack.addWidget(self.frame_player)

        self.frame_editor = FrameLineEditorWidget(
            parent=self.frame_stack,
            settings_obj=self.win.settings_obj,
        )
        self.frame_editor.changes_confirmed.connect(self._on_frame_editor_result)
        self.frame_stack.addWidget(self.frame_editor)
        self.frame_stack.setCurrentWidget(self.frame_player)

        # Video + playback on top, track table + actions below, in a splitter the user
        # can drag; its position is remembered (audit A2: the table was capped at 120 px).
        review_top = QWidget()
        review_top_layout = QVBoxLayout(review_top)
        review_top_layout.setContentsMargins(0, 0, 0, 0)
        review_top_layout.addWidget(self.frame_stack, 1)
        self.setup_playback_controls(review_top_layout)

        review_bottom = QWidget()
        review_bottom_layout = QVBoxLayout(review_bottom)
        review_bottom_layout.setContentsMargins(0, 0, 0, 0)

        self.review_splitter = QSplitter(Qt.Orientation.Vertical)
        self.review_splitter.setChildrenCollapsible(False)
        self.review_splitter.addWidget(review_top)
        self.review_splitter.addWidget(review_bottom)
        self.review_splitter.setStretchFactor(0, 3)
        self.review_splitter.setStretchFactor(1, 2)
        layout.addWidget(self.review_splitter, 1)
        saved_split = self.win.settings_obj.review_splitter_state
        self._review_split_ready = (isinstance(saved_split, QByteArray) and not saved_split.isEmpty()
                                    and self.review_splitter.restoreState(saved_split))

        self.box_icon = QSvgWidget(resource_path("assets/images/MdiSharkFinOutline.svg"), parent=self.frame_player)
        self.box_icon.setFixedSize(30, 30)
        self.box_icon.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.mask_icon = QSvgWidget(resource_path("assets/images/MdiSharkFin.svg"), parent=self.frame_player)
        self.mask_icon.setFixedSize(30, 30)
        self.mask_icon.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        # Overlay button (bottom-left of the frame, opposite the mask toggle) that
        # opens the frame line editor for the currently selected mask frame.
        edit_icon, edit_icon_size = colored_svg_icon_fit(
            resource_path("assets/images/draw-line.svg"),
            QColor("white"),
            max_edge=30,
        )
        self.edit_frame_button = QPushButton(parent=self.frame_player)
        self.edit_frame_button.setIcon(edit_icon)
        self.edit_frame_button.setIconSize(edit_icon_size)
        self.edit_frame_button.setFixedSize(edit_icon_size.width() + 4, edit_icon_size.height() + 4)
        self.edit_frame_button.setStyleSheet(FLAT_ICON_BUTTON)
        self.edit_frame_button.setToolTip("Edit Frame")
        self.edit_frame_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.edit_frame_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.edit_frame_button.clicked.connect(self.open_frame_editor)
        self.edit_frame_button.setVisible(False)

        self.toggle_display_switch = SwitchControl(
            bg_color="#777777",
            circle_color="#DDD",
            active_color="#777777",
            animation_duration=100,
            checked=False,
            change_cursor=True,
            parent=self.frame_player
        )
        self.toggle_display_switch.clicked.connect(self.toggle_display_mode)

        # Add warning when detection falls before 
        self.low_confidence_warning = QLabel(
            "⚠️ Low confidence in this detection. Please review before saving!",
            parent=self.frame_player)
        self.low_confidence_warning.setStyleSheet(f"color: {warning_text_color()};")
        self.low_confidence_warning.setScaledContents(True)
        self.low_confidence_warning.setVisible(False)

        self.frame_player.resized.connect(self.update_frame_elements)
        self.update_frame_elements()

        labels = ['Experiment', 'Video', 'ID', 'Time', 'Confidence', 'Length', 'Label', '']

        self.detection_list = QTableWidget()
        self.detection_list.setColumnCount(len(labels))
        self.detection_list.hide()
        self.detection_list.itemSelectionChanged.connect(self.show_selected_detection)
        review_bottom_layout.addWidget(self.detection_list, 1)

        # Review queue controls: order + how many tracks are still unreviewed.
        review_queue_row = QHBoxLayout()
        review_queue_row.setContentsMargins(0, 0, 0, 0)
        review_queue_row.addWidget(QLabel("Order:"))
        self.review_order_combo = TrackingComboBox()
        self.review_order_combo.addItem("Lowest confidence first", rs.ORDER_LOW_CONFIDENCE_FIRST)
        # Stored value stays "original" (rs.ORDER_ORIGINAL), so a saved choice still maps.
        self.review_order_combo.addItem("Order seen in video", rs.ORDER_SEEN_IN_VIDEO)
        self.review_order_combo.setToolTip(
            "Sharks are listed under their video; this orders the sharks within each video.\n"
            "Lowest confidence first puts the sharks the model is least sure about at the top.\n"
            "Order seen in video lists them in the order they first appear in the video."
        )
        saved_order = self.win.settings_obj.review_order
        order_index = self.review_order_combo.findData(saved_order)
        self.review_order_combo.setCurrentIndex(order_index if order_index >= 0 else 0)
        self.review_order_combo.currentIndexChanged.connect(self._on_review_order_changed)
        review_queue_row.addWidget(self.review_order_combo)
        review_queue_row.addStretch(1)
        self.unreviewed_count_label = QLabel("")
        self.unreviewed_count_label.setToolTip(
            "Tracks nobody has checked yet. Confirm Detections, or saving a label change, "
            "marks a track reviewed; only reviewed tracks are used for model training."
        )
        review_queue_row.addWidget(self.unreviewed_count_label)
        review_bottom_layout.insertLayout(0, review_queue_row)

        # The track list (initially hidden): sharks grouped under their video.
        self.historical_items = ReviewTrackTree()
        self.historical_items.hide()
        self.historical_items.track_changed.connect(self._on_track_changed)
        self.historical_items.itemCollapsed.connect(self._on_video_collapsed)
        self.historical_items.itemExpanded.connect(self._on_video_expanded)
        review_bottom_layout.addWidget(self.historical_items, 1)
        # At least the header plus ~3 rows stay visible however the splitter is dragged.
        self.detection_list.setMinimumHeight(
            self.detection_list.horizontalHeader().sizeHint().height()
            + 3 * self.detection_list.verticalHeader().defaultSectionSize() + 4)
        self.historical_items.setMinimumHeight(
            self.historical_items.header().sizeHint().height()
            + 3 * self.detection_list.verticalHeader().defaultSectionSize() + 4)

        # Export/Upload buttons
        button_layout = QHBoxLayout()
        self.save_changes_button = QPushButton("Save Changes")  # text will change in historical mode
        self.confirm_detections_button = QPushButton("Confirm Detections")
        self.confirm_detections_button.hide()
        self.confirm_detections_button.clicked.connect(self.confirm_detections)
        self.edit_tracks_button = QPushButton("Edit Tracks")
        self.edit_tracks_button.clicked.connect(lambda: self.toggle_edit_state())
        self.save_changes_button.clicked.connect(self.export_results)
        
        button_layout.addWidget(self.edit_tracks_button)
        button_layout.addWidget(self.save_changes_button)
        button_layout.addWidget(self.confirm_detections_button)
        review_bottom_layout.addLayout(button_layout)

        # Finish Review Setup
        self.setup_review_dropdown()
        self.review_dropdown.currentIndexChanged.connect(self.render_historical_experiments)
        self.review_dropdown.currentIndexChanged.connect(self._update_review_dropdown_tooltip)
        self.setup_review_shortcuts()

    def _initial_review_split(self):
        """First time Review is shown without a saved split: give the table 40 % of the
        height. QSplitter scales the parts it has, and the table starts hidden (tiny),
        so without this it would stay ~3 rows however tall the window is."""
        if getattr(self, "_review_split_ready", False) or not self.isVisible():
            return
        total = sum(self.review_splitter.sizes())
        if total <= 0:
            return
        self.review_splitter.setSizes([int(total * 0.6), total - int(total * 0.6)])
        self._review_split_ready = True

    # --- API for the shell and the processing controller ---------------------------

    def show_run(self, experiment):
        """Show a finished run's experiment (after the shell set the confirm flags)."""
        self.switch_detection_list(show_historical=True)
        self.setup_review_dropdown(select_experiment=experiment)
        self.edit_mode = False
        self.render_historical_experiments()
        self._enable_review_frame_controls()

    def resolve_unsaved_changes(self):
        """Before leaving Review: offer to save pending label changes. False = stay."""
        if len(self.historical_label_changes) > 0:
            msg_box = QMessageBox(self.win)
            msg_box.setWindowTitle("Unsaved Label Changes")
            msg_box.setText("You have unsaved label changes. Save changes before returning home?")

            save_button = msg_box.addButton("Save and Return", QMessageBox.ButtonRole.YesRole)
            discard_button = msg_box.addButton("Return Without Saving", QMessageBox.ButtonRole.NoRole)
            cancel_button = msg_box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            msg_box.layout().setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)

            msg_box.exec()
            clicked_button = msg_box.clickedButton()

            if clicked_button == save_button:
                self._save_historical_label_changes()
            elif clicked_button == discard_button:
                self.historical_label_changes = {}
            else:
                return False
        return True

    def reset(self):
        """Back to Home: clear the player, the tracks and the review flags."""
        self.frame_player.clear_frame()
        self.sorted_tracks = []
        self.current_detection_index = 0
        self.confirming_detections = False
        self.reviewing_history = False
        self.edit_mode = False

    def splitter_state(self):
        """The table/player split to remember, or None before Review was first shown."""
        if getattr(self, "_review_split_ready", False):
            return self.review_splitter.saveState()
        return None
