"""The bundled build identifier (moved from sharkeye_app.py; no Qt)."""
import json

from utility import resource_path


def get_build_info():
    """Return the bundled build identifier (os/commit/committed_at) written by SharkEye.spec.

    Returns None for dev runs or unstamped builds where version.json is absent, so the
    caller can skip the update check (there is nothing to compare against).
    """
    try:
        with open(resource_path("version.json"), "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict) and data.get("commit") and data.get("os"):
        return data
    return None
