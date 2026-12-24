"""Ground sample distance and shark length: the one implementation.

The SAM length (``calculate_shark_length_from_pixel``, mask pixels -> feet) and the
tracker's per-detection box length (``CustomTracker._pixel_size_m``) both use
``ground_pixel_size_m``: project the drone's horizontal field of view onto the ground
and divide by the frame's pixel width. Moved here from ``segmentation_model`` and
``tracking`` (refactor step 3) so the two can no longer drift. No Qt, no torch.
"""
import math

import numpy as np

FEET_PER_METER = 3.28084

# Default camera geometry: 2.7K DJI footage flown at 40 m with a ~73 degree FOV.
ORIGINAL_WIDTH, ORIGINAL_HEIGHT = 2688, 1512
ASPECT_RATIO = ORIGINAL_WIDTH / ORIGINAL_HEIGHT
DRONE_ALTITUDE_M = 40
DEFAULT_FOV_RADIANS = 1.274090354  # From estimate of 73 degrees

# Legacy fixed-GSD estimate (sensor/focal length at a 640 px model input). Only the
# module_GSD log line and the old calculate_shark_length use it; real lengths use
# ground_pixel_size_m.
SENSOR_WIDTH_MM = 13.2
FOCAL_LENGTH_MM = 28
MODEL_WIDTH = MODEL_HEIGHT = 640


def ground_pixel_size_m(frame_width, frame_height, drone_altitude=DRONE_ALTITUDE_M,
                        fov_radians=DEFAULT_FOV_RADIANS):
    """Meters on the ground per image pixel, for a frame of this size seen from
    ``drone_altitude`` metres with horizontal FOV ``fov_radians``."""
    aspect_ratio = frame_width / frame_height
    long_side = (2 * aspect_ratio * drone_altitude * math.tan(fov_radians / 2)) / np.sqrt(1 + aspect_ratio ** 2)
    return long_side / frame_width


def calculate_shark_length_from_pixel(
    shark_pixel_length,
    original_width=ORIGINAL_WIDTH,
    original_height=ORIGINAL_HEIGHT,
    drone_altitude=DRONE_ALTITUDE_M,
    fov_radians=DEFAULT_FOV_RADIANS,
):
    """Calculate shark length in feet based on pixel_length"""
    pixel_size_m = ground_pixel_size_m(original_width, original_height, drone_altitude, fov_radians)
    length_m = shark_pixel_length * pixel_size_m
    return length_m * FEET_PER_METER  # Convert meters to feet


# --- Legacy fixed-GSD helpers (kept for existing callers) ---
def calculate_gsd(altitude, sensor_width, focal_length, image_width):
    """Calculate Ground Sample Distance (GSD)"""
    return (altitude * sensor_width) / (focal_length * image_width)


GSD = calculate_gsd(DRONE_ALTITUDE_M, SENSOR_WIDTH_MM, FOCAL_LENGTH_MM, MODEL_WIDTH)


def calculate_shark_length(bbox):
    """Calculate shark length in feet based on bounding box"""
    _, _, _, height = bbox
    adjusted_height = height * (MODEL_HEIGHT / MODEL_WIDTH)
    length_m = adjusted_height * GSD
    # depth_correction_factor = (1 + DRONE_ALTITUDE_M) / DRONE_ALTITUDE_M
    return length_m * FEET_PER_METER  # * depth_correction_factor  # Convert meters to feet


def calculate_bbox_area(bbox):
    """Calculate area of bbox detection"""
    _, _, width, height = bbox
    return width * height


def calculate_adjusted_shark_length(length_raw):
    """Calculate adjusted shark length in feet using correction factors"""
    asl_correction_factor = 1
    depth_correction_factor = (1 + DRONE_ALTITUDE_M)/DRONE_ALTITUDE_M
    length_adj = length_raw * asl_correction_factor * depth_correction_factor
    return length_adj
