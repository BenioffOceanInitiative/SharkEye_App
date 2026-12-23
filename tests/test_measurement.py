"""sharkeye.domain.measurement: the one GSD/length implementation (refactor step 3).

Pins it to the two copies it replaced (segmentation_model.calculate_shark_length_from_pixel
and CustomTracker._pixel_size_m, reproduced verbatim below), bit for bit, and checks
that importing ``tracking`` no longer loads torch. numpy + scipy + cv2 only; no Qt, no
torch, no weights. The golden pipeline test covers the end-to-end lengths.
"""
import math
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from sharkeye.domain import measurement as m  # noqa: E402


def _old_sam_length(px, original_width=2688, original_height=1512, drone_altitude=40,
                    fov_radians=1.274090354):
    """segmentation_model.calculate_shark_length_from_pixel before step 3."""
    aspect_ratio = original_width / original_height
    long_side = (2 * aspect_ratio * drone_altitude * math.tan(fov_radians / 2)) / np.sqrt(1 + aspect_ratio ** 2)
    pixel_size_m = long_side / original_width
    length_m = px * pixel_size_m
    return length_m * 3.28084


def _old_tracker_pixel_size(frame_width, frame_height, drone_altitude, fov_radians):
    """CustomTracker._pixel_size_m before step 3."""
    aspect_ratio = frame_width / frame_height
    long_side = ((2 * aspect_ratio * drone_altitude * math.tan(fov_radians / 2))
                 / math.sqrt(1 + aspect_ratio ** 2))
    return long_side / frame_width


GEOMETRIES = [
    # (width, height, altitude, fov)
    (2688, 1512, 40, 1.274090354),
    (2688, 1512, 40.0, math.radians(63.5)),
    (5472, 3078, 40.0, math.radians(82.9)),
    (1920, 1080, 25.5, math.radians(73)),
    (3840, 2160, 60, 1.2),
]


class MeasurementTest(unittest.TestCase):
    def test_sam_length_bit_identical(self):
        for w, h, alt, fov in GEOMETRIES:
            for px in (0, 1, 57.3, 412.0, 1234.5678):
                with self.subTest(w=w, h=h, alt=alt, fov=fov, px=px):
                    new = m.calculate_shark_length_from_pixel(px, original_width=w, original_height=h,
                                                              drone_altitude=alt, fov_radians=fov)
                    old = _old_sam_length(px, w, h, alt, fov)
                    self.assertEqual(new, old)
                    self.assertEqual(type(new), type(old))

    def test_sam_length_defaults(self):
        self.assertEqual(m.calculate_shark_length_from_pixel(300.0), _old_sam_length(300.0))

    def test_tracker_pixel_size_bit_identical(self):
        import tracking
        t = tracking.CustomTracker(min_frames=5, confidence_threshold=0.4)
        for w, h, alt, fov in GEOMETRIES:
            t.drone_altitude, t.fov_radians = alt, fov
            with self.subTest(w=w, h=h, alt=alt, fov=fov):
                new = t._pixel_size_m(w, h)
                self.assertEqual(new, _old_tracker_pixel_size(w, h, alt, fov))
                self.assertIs(type(new), float)
                # The SAM length and the box length now share one ground pixel size.
                self.assertEqual(new, float(m.ground_pixel_size_m(w, h, alt, fov)))

    def test_box_length_uses_same_calibration(self):
        import tracking
        t = tracking.CustomTracker(min_frames=5, confidence_threshold=0.4,
                                   fov_radians=math.radians(63.5), drone_altitude=40)
        # A box whose diagonal is 500 px reads the same as a 500 px SAM line.
        box = (0, 0, 300, 400)
        self.assertAlmostEqual(t._bbox_length_ft(box, 2688, 1512),
                               m.calculate_shark_length_from_pixel(
                                   500, 2688, 1512, 40, math.radians(63.5)), places=12)

    def test_legacy_constants_unchanged(self):
        self.assertEqual((m.ORIGINAL_WIDTH, m.ORIGINAL_HEIGHT), (2688, 1512))
        self.assertEqual(m.DRONE_ALTITUDE_M, 40)
        self.assertEqual(m.DEFAULT_FOV_RADIANS, 1.274090354)
        self.assertEqual(m.GSD, (40 * 13.2) / (28 * 640))
        self.assertEqual(m.calculate_shark_length((0, 0, 0, 100)), 100 * m.GSD * 3.28084)
        self.assertEqual(m.calculate_adjusted_shark_length(10), 10 * 1 * (41 / 40))

    def test_tracking_reexports(self):
        import tracking
        for name in ("calculate_gsd", "GSD", "calculate_shark_length", "calculate_bbox_area",
                     "calculate_adjusted_shark_length", "DRONE_ALTITUDE_M", "ORIGINAL_WIDTH",
                     "ASPECT_RATIO", "DEFAULT_FOV_RADIANS", "calculate_shark_length_from_pixel"):
            with self.subTest(name=name):
                self.assertIs(getattr(tracking, name), getattr(m, name))

    def test_tracking_import_does_not_load_torch(self):
        code = ("import sys; sys.path.insert(0, %r); import tracking, sharkeye.storage.experiment; "
                "print('torch' in sys.modules, 'segment_anything' in sys.modules, "
                "'PyQt6' in sys.modules)" % str(ROOT / "src"))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             timeout=120, cwd=str(ROOT))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False False False")


if __name__ == "__main__":
    unittest.main()
