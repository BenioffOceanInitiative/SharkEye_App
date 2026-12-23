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
# Device pixel ratios an icon carries pixmaps for. QIcon picks the closest one for the
# screen it is drawn on, so a 1x icon is never upscaled on a Retina/HiDPI display and the
# icon stays sharp when the window moves between monitors (audit A4).
_ICON_SCALES = (1.0, 2.0, 3.0)
# Opacity of the Disabled-mode pixmap, so icons in disabled widgets look disabled (A9).
_DISABLED_OPACITY = 0.35


def _render_tinted(renderer, width, height, color, scale, opacity=1.0):
    pixmap = QPixmap(max(1, round(width * scale)), max(1, round(height * scale)))
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    tint = QColor(color)
    tint.setAlphaF(tint.alphaF() * opacity)
    painter.fillRect(pixmap.rect(), tint)
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap


def colored_svg_icon(svg_path: str, color: QColor, size: int | QSize = 16) -> QIcon:
    """Render an SVG tinted to a solid ``color`` (used to theme monochrome glyphs).

    ``size`` may be an int (square) or a ``QSize`` to preserve a non-square aspect ratio.
    The icon holds pixmaps at 1x, 2x and 3x (and a faded Disabled-mode set), so it is
    sharp at any device pixel ratio.
    """
    renderer = QSvgRenderer(svg_path)
    if isinstance(size, QSize):
        width, height = max(size.width(), 1), max(size.height(), 1)
    else:
        width = height = max(int(size), 1)
    icon = QIcon()
    for scale in _ICON_SCALES:
        icon.addPixmap(_render_tinted(renderer, width, height, color, scale))
        icon.addPixmap(
            _render_tinted(renderer, width, height, color, scale, _DISABLED_OPACITY),
            QIcon.Mode.Disabled,
        )
    return icon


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


def apply_theme(app) -> None:
    """Install the app-wide stylesheet. Call once after creating the QApplication."""
    app.setStyleSheet(app_stylesheet())
