"""Small text helpers used by the GUI (moved verbatim from sharkeye_app.py)."""
import pandas as pd


def format_time(seconds: float) -> str:
    """Format seconds into a readable time string."""
    if seconds < 60:
        return f"{seconds:.2f} seconds"
    elif seconds < 120:
        return f"1 minute {seconds % 60:.0f} seconds"
    else:
        minutes = int(seconds // 60)
        remaining_seconds = int(seconds % 60)
        return f"{minutes} minutes {remaining_seconds} seconds"


def _csv_value_is_empty(value) -> bool:
    """True if a CSV cell is missing, NaN, or blank (used for optional manual lengths)."""
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip() == ""


def _strip_status_emoji(text):
    """Remove the 🔎/✅/❌ status prefix from a video-list item's text."""
    for prefix in ('🔎 ', '✅ ', '❌ '):
        text = text.replace(prefix, '')
    return text
