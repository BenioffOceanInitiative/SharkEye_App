// Length calibration shared with tracking.py / segmentation_model.calculate_shark_length_from_pixel.
import 'dart:math' as math;

/// Metres covered by the long side of a frame of `width`x`height` pixels captured from
/// `altitudeM` with a diagonal field of view of `fovRadians`.
double pixelSizeMetres({
  required int width,
  required int height,
  required double altitudeM,
  required double fovRadians,
}) {
  final ar = width / height;
  final longSide = (2 * ar * altitudeM * math.tan(fovRadians / 2)) / math.sqrt(1 + ar * ar);
  return longSide / width;
}

double lengthFeetFromPixels({
  required double pixels,
  required int width,
  required int height,
  required double altitudeM,
  required double fovRadians,
}) =>
    pixels * pixelSizeMetres(width: width, height: height, altitudeM: altitudeM, fovRadians: fovRadians) * 3.28084;

/// frame_line_editor.format_length_feet: 8.4 -> "8ft4in".
String formatFeetInches(double lengthFt) {
  final feet = lengthFt.floor();
  final inches = ((lengthFt - feet) * 12).floor();
  return '${feet}ft${inches}in';
}
