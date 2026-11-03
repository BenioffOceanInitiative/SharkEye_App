"""Central theming for SharkEye.

Consolidates color decisions and reusable Qt style snippets that were previously scattered
across inline ``setStyleSheet`` calls, and keeps them adaptive to the OS light/dark palette.
Import colors and styles from here instead of hardcoding them in widgets so the app stays
consistent and legible in both themes.
"""

from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QColor, QIcon, QPixmap, QPainter, QPalette
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QApplication


# --- Brand constants -------------------------------------------------------
# The home banner is a fixed brand surface (dark navy) in both themes; text and icons
# sitting on it are therefore always light regardless of the OS theme.
BRAND_NAVY = "#1d2633"
ON_BRAND = "white"


# --- Theme detection -------------------------------------------------------
def is_dark_mode() -> bool:
    """Best-effort detection of the OS/app dark color scheme."""
    app = QApplication.instance()
    if app is None:
        return False
    return app.palette().color(QPalette.ColorRole.Window).lightness() < 128


def theme_icon_color() -> QColor:
    """Icon tint that keeps contrast against the themed window background."""
    return QColor("white") if is_dark_mode() else QColor("#4a4a4a")


def warning_text_color() -> str:
    """Amber warning text that stays legible in both light and dark mode.

    Previously hardcoded to ``#FFFFFF``, which was invisible on light backgrounds.
    """
    return "#ffd166" if is_dark_mode() else "#9a6a00"


# --- Icon helpers ----------------------------------------------------------
def colored_svg_icon(svg_path: str, color: QColor, size: int | QSize = 16) -> QIcon:
    """Render an SVG tinted to a solid ``color`` (used to theme monochrome glyphs).

    ``size`` may be an int (square) or a ``QSize`` to preserve a non-square aspect ratio.
    """
    renderer = QSvgRenderer(svg_path)
    if isinstance(size, QSize):
        width, height = max(size.width(), 1), max(size.height(), 1)
    else:
        width = height = max(int(size), 1)
    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    painter.fillRect(pixmap.rect(), color)
    painter.end()
    return QIcon(pixmap)


def colored_svg_icon_fit(
    svg_path: str, color: QColor, max_edge: int = 16
) -> tuple[QIcon, QSize]:
    """Like ``colored_svg_icon``, but keeps the SVG's native aspect ratio.

    Returns ``(icon, icon_size)`` where the longer edge is ``max_edge``.
    """
    renderer = QSvgRenderer(svg_path)
    default = renderer.defaultSize()
    if default.isEmpty():
        icon_size = QSize(max_edge, max_edge)
    elif default.width() >= default.height():
        icon_size = QSize(
            max_edge,
            max(1, round(max_edge * default.height() / default.width())),
        )
    else:
        icon_size = QSize(
            max(1, round(max_edge * default.width() / default.height())),
            max_edge,
        )
    return colored_svg_icon(svg_path, color, icon_size), icon_size


def banner_icon(svg_path: str, size: int = 20) -> QIcon:
    """Banner glyph tinted for the fixed dark brand surface (always light)."""
    return colored_svg_icon(svg_path, QColor(ON_BRAND), size)


# --- Reusable style snippets ----------------------------------------------
# Borderless, transparent icon-only button. Was copy-pasted verbatim at several sites.
FLAT_ICON_BUTTON = "background: transparent; border: none;"

# Banner button: flat + light text/glyph on the brand surface. Buttons carry an icon *and*
# a text label, so the padding keeps the two from crowding each other.
BANNER_BUTTON = (
    f"QPushButton {{ color: {ON_BRAND}; {FLAT_ICON_BUTTON} font-size: 13px;"
    " padding: 4px 10px; text-align: left; }"
    f"QPushButton:hover {{ color: {ON_BRAND}; background: rgba(255, 255, 255, 0.12);"
    " border-radius: 4px; }"
    f"QPushButton:disabled {{ color: rgba(255, 255, 255, 0.35); }}"
)


def banner_surface_style() -> str:
    """Background style for the home banner surface."""
    return f"background-color: {BRAND_NAVY};"


def app_stylesheet() -> str:
    """App-wide QSS applied once at startup as the single home for shared styling.

    Kept deliberately conservative (palette-relative rules only) so it improves consistency
    without overriding the native look of individual widgets.
    """
    return """
    QToolTip {
        border: 1px solid palette(mid);
        padding: 2px;
    }
    """


# --- Settings dialog -------------------------------------------------------
# Mirrors the Qt app's Theme.qml / SettingsDialog.qml so the PyQt6, Qt and Flutter settings
# screens look alike: navy title bar, sidebar with an accent bar on the current page, page
# heading + subtitle, bordered "card" panels and equal-width button rows.
ACCENT = "#2f80ed"
DANGER = "#d9534f"


def settings_colors() -> dict:
    """Palette for the settings dialog, resolved for the current light/dark scheme."""
    dark = is_dark_mode()
    return {
        "window": "#1e1e1e" if dark else "#f3f3f3",
        "surface": "#2a2a2a" if dark else "#ffffff",
        "alt_row": "#2f2f2f" if dark else "#f8f8f8",
        "sub_row": "#262626" if dark else "#fafafa",
        "text": "#eeeeee" if dark else "#222222",
        "subtle": "#aaaaaa" if dark else "#666666",
        "border": "#444444" if dark else "#cccccc",
        "selected": "#33405a" if dark else "#e6effc",
        "hover": "#303030" if dark else "#f2f2f2",
        "button": "#333333" if dark else "#ffffff",
        "button_hover": "#3b3b3b" if dark else "#f0f0f0",
        "disabled": "#777777" if dark else "#a0a0a0",
        "accent": ACCENT,
        "danger": DANGER,
    }


def settings_dialog_stylesheet() -> str:
    """QSS for ``SettingsDialog`` (scoped by object name so the rest of the app keeps its look)."""
    c = settings_colors()
    return f"""
    QDialog#settingsDialog {{ background: {c['window']}; }}
    QDialog#settingsDialog QLabel {{ color: {c['text']}; }}
    QWidget#settingsTitleBar {{ background: {BRAND_NAVY}; }}
    QDialog#settingsDialog QLabel#settingsTitle {{ color: {ON_BRAND}; font-size: 17px; font-weight: 600; }}
    QDialog#settingsDialog QPushButton#settingsClose {{ background: transparent; border: none; min-height: 0; padding: 4px; }}
    QDialog#settingsDialog QPushButton#settingsClose:hover {{ background: rgba(255, 255, 255, 0.12); border-radius: 4px; }}

    QListWidget#settingsSidebar {{
        background: {c['surface']}; border: none; border-right: 1px solid {c['border']};
        outline: 0; padding-top: 10px;
    }}
    QListWidget#settingsSidebar::item {{
        height: 40px; padding-left: 10px; color: {c['text']}; border: none;
        border-left: 3px solid transparent;
    }}
    QListWidget#settingsSidebar::item:hover {{ background: {c['hover']}; }}
    QListWidget#settingsSidebar::item:selected {{
        background: {c['selected']}; color: {c['accent']}; border-left: 3px solid {c['accent']};
    }}

    QDialog#settingsDialog QLabel#settingsPageTitle {{ font-size: 20px; font-weight: 700; }}
    QDialog#settingsDialog QLabel#settingsSubtle {{ color: {c['subtle']}; }}

    QFrame#settingsCard, QTableWidget#settingsCard, QScrollArea#settingsCard {{
        background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 6px;
    }}
    QTableWidget#settingsCard {{
        alternate-background-color: {c['alt_row']}; gridline-color: transparent;
        selection-background-color: transparent; color: {c['text']};
    }}
    QTableWidget#settingsCard::item {{ padding-left: 6px; border: none; }}
    QWidget#droneList {{ background: {c['surface']}; }}
    QWidget#droneResolutionRow {{ background: {c['sub_row']}; }}
    QFrame#settingsDivider {{ background: {c['border']}; border: none; }}

    QDialog#settingsDialog QPushButton {{
        min-height: 32px; padding: 0 14px; border: 1px solid {c['border']}; border-radius: 5px;
        background: {c['button']}; color: {c['text']};
    }}
    QDialog#settingsDialog QPushButton:hover {{ background: {c['button_hover']}; }}
    QDialog#settingsDialog QPushButton:disabled {{ color: {c['disabled']}; }}
    QDialog#settingsDialog QPushButton#primaryButton {{
        background: {c['accent']}; border-color: {c['accent']}; color: white; font-weight: 600;
    }}
    QDialog#settingsDialog QPushButton#primaryButton:hover {{ background: #2a72d4; }}
    QDialog#settingsDialog QPushButton#primaryButton:disabled {{
        background: {c['button']}; border-color: {c['border']}; color: {c['disabled']}; font-weight: 400;
    }}
    QDialog#settingsDialog QPushButton#flatButton, QDialog#settingsDialog QPushButton#flatDanger,
    QDialog#settingsDialog QPushButton#iconButton {{
        background: transparent; border: none; min-height: 28px; padding: 0 8px;
    }}
    QDialog#settingsDialog QPushButton#flatDanger {{ color: {c['danger']}; }}
    QDialog#settingsDialog QPushButton#flatButton:hover, QDialog#settingsDialog QPushButton#flatDanger:hover,
    QDialog#settingsDialog QPushButton#iconButton:hover {{ background: {c['hover']}; }}
    QDialog#settingsDialog QPushButton#iconButton {{ min-height: 28px; min-width: 28px; padding: 0; }}

    QDialog#settingsDialog QLineEdit, QDialog#settingsDialog QComboBox#settingsField {{
        min-height: 28px; padding: 0 8px; border: 1px solid {c['border']}; border-radius: 4px;
        background: {c['surface']}; color: {c['text']};
    }}
    QDialog#settingsDialog QLineEdit:focus {{ border-color: {c['accent']}; }}
    QComboBox#settingsPagePicker {{ min-height: 34px; padding: 0 10px; font-weight: 600; }}
    """


def apply_theme(app) -> None:
    """Install the app-wide stylesheet. Call once after creating the QApplication."""
    app.setStyleSheet(app_stylesheet())
