"""Drone / resolution / field-of-view entries (moved verbatim from sharkeye_app.py).

``settings_obj`` is anything with QSettings' ``value``/``setValue``; this module never
imports Qt.
"""
import ast
import json
import math

# Drone -> resolution -> horizontal FOV (radians): the built-in map, seeded into the
# settings on first launch. Resolution keys are the string "(width, height)".
DEFAULT_DRONE_SETTINGS = {
    "Mavic 2 Pro": {
        "Resolution": {
            "(2688, 1512)": math.radians(73)
        }
    },
    "Air 2S": {
        "Resolution": {
            "(2688, 1512)": math.radians(63.5),
            "(5472, 3078)": math.radians(82.9)
        }
    }
}


def resolution_key(width, height):
    """The drone-map key for a resolution: "(width, height)"."""
    return f"({width}, {height})"


def parse_resolution_key(key):
    """(width, height) from a stored "(width, height)" key, without eval().

    Accepts what eval() of the stored keys used to (a 2-item tuple/list of numbers) and
    raises ValueError on anything else."""
    try:
        value = ast.literal_eval(str(key).strip())
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError) as e:
        raise ValueError(f"not a resolution key: {key!r}") from e
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)):
        raise ValueError(f"not a resolution key: {key!r}")
    return value[0], value[1]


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

    from sharkeye.settings import Key  # here: sharkeye.settings imports this module
    value = settings_obj.value(Key.DRONE_SETTINGS)
    try:
        drone_settings = json.loads(value) if value else {}
    except (json.JSONDecodeError, TypeError):
        drone_settings = {}

    res_key = resolution_key(width, height)
    drone_settings.setdefault(drone_name, {}).setdefault("Resolution", {})[res_key] = fov_rad
    settings_obj.setValue(Key.DRONE_SETTINGS, json.dumps(drone_settings))
    return None
