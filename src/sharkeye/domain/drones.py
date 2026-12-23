"""Drone / resolution / field-of-view entries (moved verbatim from sharkeye_app.py).

``settings_obj`` is anything with QSettings' ``value``/``setValue``; this module never
imports Qt.
"""
import json


def add_drone_to_settings(settings_obj, drone_name, width, height, fov_input):
    """Validate and persist one drone/resolution entry into the ``drone_settings`` JSON.

    Shared by the Settings page's "Add New Drone" button and the home screen's
    "Add New Drone…" dropdown entry so the validation rules live in one place.
    Returns an error message on rejection, or ``None`` on success.
    """
    drone_name = (drone_name or "").strip()
    width = (width or "").strip()
    height = (height or "").strip()
    fov_input = (fov_input or "").strip()

    if not drone_name or not width or not height or not fov_input:
        return "All fields must be filled."
    if not width.isdigit() or not height.isdigit():
        return "Width and Height must be positive integers."
    try:
        fov_rad = float(fov_input)
        if fov_rad <= 0:
            raise ValueError
    except ValueError:
        return "FOV must be a positive number (in radians)."

    value = settings_obj.value("drone_settings")
    try:
        drone_settings = json.loads(value) if value else {}
    except (json.JSONDecodeError, TypeError):
        drone_settings = {}

    res_key = f"({width}, {height})"
    drone_settings.setdefault(drone_name, {}).setdefault("Resolution", {})[res_key] = fov_rad
    settings_obj.setValue("drone_settings", json.dumps(drone_settings))
    return None
