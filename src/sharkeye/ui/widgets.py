"""Small reusable widgets (moved unchanged from sharkeye_app.py; the old
``class QComboBox(QComboBox)`` shadow is now ``TrackingComboBox``)."""
from PyQt6.QtWidgets import QComboBox
from PyQt6.QtCore import Qt
from sharkeye.ui.switch_control import SwitchControl


class SwitchControl(SwitchControl):
    """
    Child class of SwitchControl that:
    - Removes dragging behavior
    - Allows clicking anywhere (including the circle) to toggle
    - Preserves animations and appearance
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # The base widget is a QCheckBox custom-painted as a pill switch. On macOS the
        # native style still draws a focus ring around the (invisible) checkbox indicator,
        # which surfaces as a stray square over the switch handle. The switch is toggled by
        # clicking, so suppress that focus ring; harmless/no-op on other platforms.
        self.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)

        #
        # Disable dragging on the circle
        # but allow its click to toggle the parent switch
        #
        self.__circle.mousePressEvent = self._circle_click
        self.__circle.mouseMoveEvent  = lambda e: None    # no dragging
        self.__circle.mouseReleaseEvent = lambda e: None  # no drag logic

    # --------------------------
    # Circle click handler
    # --------------------------
    def _circle_click(self, event):
        # Clicking the circle should toggle exactly like clicking the background
        new_state = not self.isChecked()
        self.start_animation(new_state)
        self.toggled.emit(new_state)
        self.clicked.emit(new_state)
        event.accept()

    # --------------------------
    # Override parent drag logic
    # --------------------------
    def mousePressEvent(self, event):
        # No drag detection → act like a normal checkbox
        event.accept()

    def mouseMoveEvent(self, event):
        # Ignore movement completely
        event.ignore()

    def mouseReleaseEvent(self, event):
        # Always toggle on release
        new_state = not self.isChecked()
        self.start_animation(new_state)
        self.toggled.emit(new_state)
        self.clicked.emit(new_state)
        event.accept()
    
    def reset_position(self, checked=False, animate=False):
        if animate:
            self.start_animation(checked)
        else:
            if checked:
                self.__circle.move(self.width() - 26, 3)
                self.setChecked(True)
            else:
                self.__circle.move(3, 3)
                self.setChecked(False)
        self.update()


class TrackingComboBox(QComboBox):
    """A QComboBox that remembers ``previous_text`` (the review tables use it)."""
    def __init__(self):
        super().__init__()
        self.previous_text = self.currentText()
    #     self.currentIndexChanged.connect(self._save_previous_text)

    # def _save_previous_text(self):
    #     self.previous_text = self.currentText()
