"""Layout helpers shared by the Settings pages."""
from PyQt6.QtWidgets import QHBoxLayout


def settings_action_row(*buttons):
    """The Save/Reset row every Settings page ends with: right-aligned, equal widths,
    Reset before Save, Save as the default button (audit A6; each page used to build
    its own row, with widths from 105 to 490 px)."""
    row = QHBoxLayout()
    row.setContentsMargins(0, 8, 0, 0)
    row.addStretch(1)
    width = max(b.sizeHint().width() for b in buttons) if buttons else 0
    for button in buttons:
        button.setMinimumWidth(max(width, 110))
        if button.text() == "Save":
            button.setDefault(True)
        row.addWidget(button)
    return row
