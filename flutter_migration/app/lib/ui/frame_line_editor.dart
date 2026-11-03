// In-place manual length editor (frame_line_editor.FrameLineEditorWidget): zoom/pan a frame,
// tap/click along the shark to build a nose-to-tail polyline, and convert its pixel length to
// feet from the drone's FOV profile + altitude. Tap empty space to add a point, drag a point to
// move it (with a magnifier), tap a point to select it and show its × delete button. Overlays
// sit inside the frame area: Drone + Altitude and instructions (top-left), Cancel/Confirm
// Changes (bottom-left), Undo + Clear (bottom-right), and a length HUD by the active point.
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/gestures.dart';
import 'package:flutter/services.dart';

import '../core/length_math.dart';
import '../core/settings.dart';
import 'frame_player.dart' show fitRect;
import 'theme.dart';
import 'widgets.dart';

class FrameLineResult {
  const FrameLineResult({required this.lengthPixels, required this.lengthFeet, required this.drone, required this.altitudeM, required this.points});
  final double lengthPixels;
  final double? lengthFeet;
  final String? drone;
  final double? altitudeM;
  final List<Offset> points;
}

class FrameLineEditor extends StatefulWidget {
  const FrameLineEditor({
    super.key,
    required this.imageBytes,
    required this.settings,
    required this.onDone,
    this.initialDrone,
    this.initialAltitude,
    this.captureResolution,
  });
  final Uint8List imageBytes;
  final AppSettings settings;
  /// Called with the result on Confirm Changes, or null on Cancel Changes.
  final ValueChanged<FrameLineResult?> onDone;
  final String? initialDrone;
  final double? initialAltitude;
  /// Native capture size, when the frame on screen is a downscaled clip frame.
  final (int, int)? captureResolution;

  @override
  State<FrameLineEditor> createState() => _FrameLineEditorState();
}

/// One-pointer gesture in progress: a tap or drag that started on point [hit] (or on empty
/// space when null). It becomes a drag once it moves [_tapSlop] px from [start].
class _Gesture {
  _Gesture(this.pointer, this.start, this.hit);
  final int pointer;
  final Offset start;
  final int? hit;
  bool moved = false;
}

class _FrameLineEditorState extends State<FrameLineEditor> {
  static const _tapSlop = 8.0;
  static final _hitRadius = isTouchPlatform ? 28.0 : 22.0;
  static const _loupeRadius = 56.0;
  static const _loupeMagnification = 3.0;

  ui.Image? _image;
  double _zoom = 1; // multiplier over the fit scale
  Offset _pan = Offset.zero; // extra offset in widget px
  final List<Offset> _points = []; // image coordinates, nose -> tail
  final List<List<Offset>> _undo = []; // point-list snapshots before each edit
  int? _selected; // point showing the delete button
  int? _dragging; // point being dragged (drives the loupe + HUD)
  int? _hover; // point under the mouse (cursor feedback)
  _Gesture? _gesture;
  final Set<int> _pointers = {};
  String? _drone;
  late final TextEditingController _altitude =
      TextEditingController(text: _fmt(widget.initialAltitude ?? 40.0));
  final _focus = FocusNode();
  Size _lastSize = Size.zero;
  double _scaleStart = 1;

  static String _fmt(double v) => v == v.roundToDouble() ? v.toStringAsFixed(0) : v.toString();

  @override
  void initState() {
    super.initState();
    final names = widget.settings.droneNames;
    final preferred = widget.initialDrone ?? widget.settings.lastDroneType;
    _drone = names.contains(preferred) ? preferred : (names.isEmpty ? null : names.first);
    _decode();
    widget.settings.addListener(_onSettings);
  }

  void _onSettings() => setState(() {});

  Future<void> _decode() async {
    // Full resolution on purpose: this screen exists to place points precisely when zoomed in.
    final codec = await ui.instantiateImageCodec(widget.imageBytes);
    final frame = await codec.getNextFrame();
    codec.dispose();
    if (mounted) {
      setState(() => _image = frame.image);
    } else {
      frame.image.dispose();
    }
  }

  @override
  void dispose() {
    widget.settings.removeListener(_onSettings);
    _image?.dispose();
    _altitude.dispose();
    _focus.dispose();
    super.dispose();
  }

  // --- geometry ------------------------------------------------------------------------------

  Size get _imageSize => _image == null ? Size.zero : Size(_image!.width.toDouble(), _image!.height.toDouble());

  /// Displayed image rect for the current zoom/pan (fit, then zoomed about the centre).
  Rect _contentRect(Size box) {
    final fit = fitRect(_imageSize, box);
    if (fit.isEmpty) return Rect.zero;
    final w = fit.width * _zoom, h = fit.height * _zoom;
    final center = box.center(Offset.zero) + _pan;
    return Rect.fromCenter(center: center, width: w, height: h);
  }

  Offset? _toImage(Offset widgetPos, Size box) {
    final r = _contentRect(box);
    if (r.isEmpty) return null;
    final x = (widgetPos.dx - r.left) / r.width * _imageSize.width;
    final y = (widgetPos.dy - r.top) / r.height * _imageSize.height;
    if (x < 0 || y < 0 || x > _imageSize.width || y > _imageSize.height) return null;
    return Offset(x, y);
  }

  /// Like [_toImage] but clamps to the image bounds (a dragged point can't leave the frame).
  Offset? _toImageClamped(Offset widgetPos, Size box) {
    final r = _contentRect(box);
    if (r.isEmpty) return null;
    final x = (widgetPos.dx - r.left) / r.width * _imageSize.width;
    final y = (widgetPos.dy - r.top) / r.height * _imageSize.height;
    return Offset(x.clamp(0, _imageSize.width), y.clamp(0, _imageSize.height));
  }

  Offset _toWidget(Offset imagePos, Size box) {
    final r = _contentRect(box);
    return Offset(r.left + imagePos.dx / _imageSize.width * r.width, r.top + imagePos.dy / _imageSize.height * r.height);
  }

  void _clampPan(Size box) {
    final r = _contentRect(box);
    // Keep the image covering the viewport when zoomed in; centre it when it fits.
    double dx = _pan.dx, dy = _pan.dy;
    if (r.width <= box.width) {
      dx = 0;
    } else {
      final maxShift = (r.width - box.width) / 2;
      dx = dx.clamp(-maxShift, maxShift);
    }
    if (r.height <= box.height) {
      dy = 0;
    } else {
      final maxShift = (r.height - box.height) / 2;
      dy = dy.clamp(-maxShift, maxShift);
    }
    _pan = Offset(dx, dy);
  }

  void _zoomAt(double factor, Offset anchor, Size box) {
    final before = _toImage(anchor, box);
    _zoom = (_zoom * factor).clamp(1.0, 12.0);
    if (before != null) {
      // Keep the image point under the cursor fixed.
      final after = _toWidget(before, box);
      _pan += anchor - after;
    }
    _clampPan(box);
  }

  /// Nearest point within the on-screen hit radius (constant regardless of zoom), or null.
  int? _hitTest(Offset widgetPos, Size box) {
    int? best;
    var bestDist = _hitRadius;
    for (var i = 0; i < _points.length; i++) {
      final d = (_toWidget(_points[i], box) - widgetPos).distance;
      if (d <= bestDist) {
        best = i;
        bestDist = d;
      }
    }
    return best;
  }

  // --- measurement ---------------------------------------------------------------------------

  double? get _lengthPx {
    if (_points.length < 2) return null;
    var total = 0.0;
    for (var i = 1; i < _points.length; i++) {
      total += (_points[i] - _points[i - 1]).distance;
    }
    return total;
  }

  double? get _fovRadians {
    final d = _drone;
    if (d == null) return null;
    final res = widget.captureResolution ?? (_image == null ? null : (_image!.width, _image!.height));
    if (res == null) return null;
    return widget.settings.fovRadians(d, res.$1, res.$2);
  }

  double? get _altitudeM => double.tryParse(_altitude.text.trim());

  double? _feet(double px) {
    final fov = _fovRadians, alt = _altitudeM, img = _image;
    if (fov == null || alt == null || img == null) return null;
    return lengthFeetFromPixels(pixels: px, width: img.width, height: img.height, altitudeM: alt, fovRadians: fov);
  }

  String? get _hudText {
    final px = _lengthPx;
    if (px == null) return null;
    final ft = _feet(px);
    return ft == null ? '${px.toStringAsFixed(1)} px' : '${formatFeetInches(ft)}  (${px.toStringAsFixed(1)} px)';
  }

  void _confirm() {
    final px = _lengthPx;
    if (px == null) {
      widget.onDone(FrameLineResult(lengthPixels: 0, lengthFeet: null, drone: _drone, altitudeM: _altitudeM, points: const []));
      return;
    }
    widget.onDone(FrameLineResult(lengthPixels: px, lengthFeet: _feet(px), drone: _drone, altitudeM: _altitudeM, points: List.of(_points)));
  }

  // --- edits (each one is undoable) ------------------------------------------------------------

  void _snapshot() => _undo.add(List.of(_points));

  void _addPoint(Offset imagePos) => setState(() {
        _snapshot();
        _points.add(imagePos);
        _selected = null;
      });

  void _deletePoint(int index) => setState(() {
        _snapshot();
        _points.removeAt(index); // neighbours of a middle point join up
        _selected = null;
        _hover = null;
      });

  void _clear() {
    if (_points.isEmpty) return;
    setState(() {
      _snapshot();
      _points.clear();
      _selected = null;
    });
  }

  void _undoLast() {
    if (_undo.isEmpty) return;
    setState(() {
      _points
        ..clear()
        ..addAll(_undo.removeLast());
      _selected = null;
      _dragging = null;
    });
  }

  // --- input ---------------------------------------------------------------------------------
  // One pointer: tap empty space = add a point, tap a point = select it (shows ×), drag a
  // point = move it, drag empty space = pan. Two pointers (pinch / two-finger drag) zoom and
  // pan via the GestureDetector and cancel any one-pointer gesture.

  void _onPointerDown(PointerDownEvent e, Size box) {
    _focus.requestFocus();
    _pointers.add(e.pointer);
    if (_image == null) return;
    if (_pointers.length > 1) {
      _endGesture();
      return;
    }
    final hit = _hitTest(e.localPosition, box);
    if (e.kind == PointerDeviceKind.mouse && e.buttons & kSecondaryMouseButton != 0) {
      if (hit != null) _deletePoint(hit);
      return;
    }
    if (e.buttons & kPrimaryButton == 0) return;
    _gesture = _Gesture(e.pointer, e.localPosition, hit);
  }

  void _onPointerMove(PointerMoveEvent e, Size box) {
    final g = _gesture;
    if (g == null || g.pointer != e.pointer) return;
    if (!g.moved) {
      if ((e.localPosition - g.start).distance < _tapSlop) return;
      g.moved = true;
      if (g.hit != null) {
        _snapshot();
        _dragging = g.hit;
      } else {
        // Catch up the pan with the movement swallowed by the tap slop.
        setState(() {
          _pan += e.localPosition - g.start - e.delta;
          _clampPan(box);
        });
      }
    }
    if (g.hit != null) {
      final ip = _toImageClamped(e.localPosition, box);
      if (ip != null) setState(() => _points[g.hit!] = ip);
    } else {
      setState(() {
        _pan += e.delta;
        _clampPan(box);
      });
    }
  }

  void _onPointerUp(PointerUpEvent e, Size box) {
    _pointers.remove(e.pointer);
    final g = _gesture;
    if (g == null || g.pointer != e.pointer) return;
    _gesture = null;
    if (g.moved) {
      _endGesture();
      return;
    }
    if (g.hit != null) {
      setState(() => _selected = _selected == g.hit ? null : g.hit);
    } else {
      final ip = _toImage(e.localPosition, box);
      if (ip != null) _addPoint(ip);
    }
  }

  void _onPointerCancel(PointerCancelEvent e) {
    _pointers.remove(e.pointer);
    if (_gesture?.pointer == e.pointer) _endGesture();
  }

  void _endGesture() {
    _gesture = null;
    if (_dragging != null) setState(() => _dragging = null);
  }

  void _onHover(PointerHoverEvent e, Size box) {
    final hit = _hitTest(e.localPosition, box);
    if (hit != _hover) setState(() => _hover = hit);
  }

  KeyEventResult _onKey(FocusNode node, KeyEvent event) {
    // Only when the editor itself has focus, so Backspace/Cmd+Z still edit the altitude field.
    if (!_focus.hasPrimaryFocus || event is KeyUpEvent) return KeyEventResult.ignored;
    final key = event.logicalKey;
    final kb = HardwareKeyboard.instance;
    if (key == LogicalKeyboardKey.keyZ && (kb.isMetaPressed || kb.isControlPressed)) {
      _undoLast();
      return KeyEventResult.handled;
    }
    if ((key == LogicalKeyboardKey.delete || key == LogicalKeyboardKey.backspace) && _selected != null) {
      _deletePoint(_selected!);
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.escape && _selected != null) {
      setState(() => _selected = null);
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }

  @override
  Widget build(BuildContext context) {
    final drones = widget.settings.droneNames;
    return Focus(
      focusNode: _focus,
      autofocus: true,
      onKeyEvent: _onKey,
      child: LayoutBuilder(builder: (context, constraints) {
        final box = Size(constraints.maxWidth, constraints.maxHeight);
        if (box != _lastSize) {
          _lastSize = box;
          WidgetsBinding.instance.addPostFrameCallback((_) {
            if (mounted) setState(() => _clampPan(box));
          });
        }
        final rect = _contentRect(box);
        final frame = rect.isEmpty ? Offset.zero & box : rect.intersect(Offset.zero & box);
        const margin = 8.0;
        final widgetPoints = [for (final p in _points) _toWidget(p, box)];
        // The HUD follows the dragged point, otherwise the last (tail) point.
        final hudIndex = _dragging ?? (_points.isEmpty ? null : _points.length - 1);
        final hudPos = hudIndex == null ? null : widgetPoints[hudIndex];
        final hudText = _hudText;
        final selected = _selected != null && _selected! < _points.length ? _selected : null;
        final deleteSize = isTouchPlatform ? 36.0 : 28.0;
        final verb = isTouchPlatform ? 'Tap' : 'Click';
        return Stack(fit: StackFit.expand, children: [
          const ColoredBox(color: Colors.black),
          // Image + polyline. Listener handles taps/drags; GestureDetector adds pinch zoom and
          // two-finger pan.
          Listener(
            onPointerDown: (e) => _onPointerDown(e, box),
            onPointerMove: (e) => _onPointerMove(e, box),
            onPointerUp: (e) => _onPointerUp(e, box),
            onPointerCancel: _onPointerCancel,
            onPointerHover: (e) => _onHover(e, box),
            onPointerSignal: (s) {
              if (s is PointerScrollEvent) {
                setState(() => _zoomAt(s.scrollDelta.dy < 0 ? 1.15 : 1 / 1.15, s.localPosition, box));
              }
            },
            child: MouseRegion(
              cursor: _dragging != null
                  ? SystemMouseCursors.grabbing
                  : _hover != null
                      ? SystemMouseCursors.grab
                      : SystemMouseCursors.precise,
              child: GestureDetector(
                onScaleStart: (_) => _scaleStart = _zoom,
                onScaleUpdate: (d) {
                  if (d.pointerCount >= 2) {
                    setState(() {
                      _pan += d.focalPointDelta;
                      final target = (_scaleStart * d.scale).clamp(1.0, 12.0);
                      _zoomAt(target / _zoom, d.localFocalPoint, box);
                    });
                  }
                },
                child: CustomPaint(
                  painter: _EditorPainter(
                    image: _image,
                    rect: rect,
                    points: widgetPoints,
                    color: widget.settings.annotationColor,
                    highlighted: _dragging ?? selected,
                    handleRadius: isTouchPlatform ? 9 : 6,
                  ),
                ),
              ),
            ),
          ),
          // Top-left: Drone + Altitude, with the how-to line underneath.
          Positioned(
            left: frame.left + margin,
            top: frame.top + margin,
            right: box.width - frame.right + margin,
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              _OverlayPanel(
                child: Row(mainAxisSize: MainAxisSize.min, children: [
                  const Text('Drone:', style: TextStyle(color: Colors.white)),
                  const SizedBox(width: 8),
                  SizedBox(
                    width: 150,
                    child: ComboBox<String>(value: _drone, items: drones, onChanged: (v) => setState(() => _drone = v)),
                  ),
                  const SizedBox(width: 12),
                  const Text('Altitude (m):', style: TextStyle(color: Colors.white)),
                  const SizedBox(width: 8),
                  SizedBox(
                    width: 70,
                    child: TextField(
                      controller: _altitude,
                      inputFormatters: [FilteringTextInputFormatter.allow(RegExp(r'[0-9.]'))],
                      onChanged: (_) => setState(() {}),
                    ),
                  ),
                ]),
              ),
              const SizedBox(height: 6),
              IgnorePointer(
                child: Container(
                  constraints: const BoxConstraints(maxWidth: 420),
                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                  decoration: BoxDecoration(color: Colors.black.withValues(alpha: 0.6), borderRadius: BorderRadius.circular(4)),
                  child: Text(
                    '$verb along the shark from nose to tail to add points. Drag a point to adjust it; '
                    '${verb.toLowerCase()} it to delete.',
                    style: const TextStyle(color: Colors.white, fontSize: 12),
                  ),
                ),
              ),
            ]),
          ),
          // Bottom-left: Cancel / Confirm.
          Positioned(
            left: frame.left + margin,
            bottom: box.height - frame.bottom + margin,
            child: _OverlayPanel(
              child: Row(mainAxisSize: MainAxisSize.min, children: [
                QButton('Cancel Changes', onPressed: () => widget.onDone(null)),
                const SizedBox(width: 6),
                QButton('Confirm Changes', primary: true, onPressed: _confirm),
              ]),
            ),
          ),
          // Bottom-right: Undo + Clear.
          Positioned(
            right: box.width - frame.right + margin,
            bottom: box.height - frame.bottom + margin,
            child: _OverlayPanel(
              child: Row(mainAxisSize: MainAxisSize.min, children: [
                QButton('Undo', onPressed: _undo.isEmpty ? null : _undoLast, tooltip: isTouchPlatform ? null : 'Undo (Ctrl/⌘+Z)'),
                const SizedBox(width: 6),
                QButton('Clear', onPressed: _points.isEmpty ? null : _clear),
              ]),
            ),
          ),
          // Length HUD near the active point.
          if (hudPos != null && hudText != null)
            Positioned(
              left: (hudPos.dx + 14).clamp(frame.left + margin, math.max(frame.left + margin, frame.right - 180)),
              top: (hudPos.dy - 36).clamp(frame.top + margin + 44, math.max(frame.top + margin + 44, frame.bottom - 60)),
              child: IgnorePointer(
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                  decoration: BoxDecoration(color: Colors.black.withValues(alpha: 0.75), borderRadius: BorderRadius.circular(4)),
                  child: Text(hudText, style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w600)),
                ),
              ),
            ),
          // × next to the selected point.
          if (selected != null && _dragging == null)
            Positioned(
              left: widgetPoints[selected].dx + 12,
              top: widgetPoints[selected].dy - 12 - deleteSize,
              width: deleteSize,
              height: deleteSize,
              child: Semantics(
                button: true,
                label: 'Delete point',
                child: GestureDetector(
                  key: const ValueKey('frameLineEditor.deletePoint'),
                  behavior: HitTestBehavior.opaque,
                  onTap: () => _deletePoint(selected),
                  child: Container(
                    decoration: BoxDecoration(
                      color: Colors.red.shade700,
                      shape: BoxShape.circle,
                      border: Border.all(color: Colors.white, width: 2),
                    ),
                    child: Icon(Icons.close, size: deleteSize * 0.55, color: Colors.white),
                  ),
                ),
              ),
            ),
          // Magnifier above the finger/cursor while dragging a point.
          if (_dragging != null && _dragging! < _points.length && _image != null)
            _buildLoupe(box, rect, widgetPoints[_dragging!], _points[_dragging!]),
          if (_fovRadians == null && _points.length >= 2)
            Positioned(
              left: 0,
              right: 0,
              top: frame.top + margin + 96,
              child: Center(
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                  decoration: BoxDecoration(color: Colors.black.withValues(alpha: 0.6), borderRadius: BorderRadius.circular(4)),
                  child: Text('No FOV profile for this drone at this resolution — pick the drone that matches the footage',
                      style: TextStyle(color: warningTextColor(context))),
                ),
              ),
            ),
        ]);
      }),
    );
  }

  Widget _buildLoupe(Size box, Rect rect, Offset at, Offset imagePos) {
    const r = _loupeRadius, gap = 44.0;
    var center = at - const Offset(0, r + gap);
    if (center.dy - r < 0) center = at + const Offset(0, r + gap); // no room above: go below
    center = Offset(center.dx.clamp(r, math.max(r, box.width - r)), center.dy);
    final scale = rect.width / _imageSize.width * _loupeMagnification; // widget px per image px
    return Positioned(
      left: center.dx - r,
      top: center.dy - r,
      width: r * 2,
      height: r * 2,
      child: IgnorePointer(
        child: CustomPaint(
          key: const ValueKey('frameLineEditor.loupe'),
          painter: _LoupePainter(
            image: _image!,
            focus: imagePos,
            scale: scale,
            points: List.of(_points),
            color: widget.settings.annotationColor,
          ),
        ),
      ),
    );
  }
}

class _OverlayPanel extends StatelessWidget {
  const _OverlayPanel({required this.child});
  final Widget child;
  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    const touch = ButtonStyle(
      minimumSize: WidgetStatePropertyAll(Size(64, 44)),
      padding: WidgetStatePropertyAll(EdgeInsets.symmetric(horizontal: 18)),
    );
    return Container(
      padding: const EdgeInsets.all(6),
      decoration: BoxDecoration(
        color: const Color(0xFF1E1E1E).withValues(alpha: 0.8),
        borderRadius: BorderRadius.circular(6),
        border: Border.all(color: Colors.white.withValues(alpha: 0.35)),
      ),
      child: Theme(
        data: theme.copyWith(
          colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF0A5C8A), brightness: Brightness.dark),
          inputDecorationTheme: const InputDecorationTheme(isDense: true, border: OutlineInputBorder(), contentPadding: EdgeInsets.symmetric(horizontal: 8, vertical: 8)),
          // Finger-sized buttons on touch platforms (44pt minimum height).
          filledButtonTheme: isTouchPlatform ? FilledButtonThemeData(style: touch.merge(theme.filledButtonTheme.style)) : null,
          outlinedButtonTheme: isTouchPlatform ? OutlinedButtonThemeData(style: touch.merge(theme.outlinedButtonTheme.style)) : null,
        ),
        child: DefaultTextStyle.merge(style: const TextStyle(color: Colors.white), child: child),
      ),
    );
  }
}

class _EditorPainter extends CustomPainter {
  _EditorPainter({
    required this.image,
    required this.rect,
    required this.points,
    required this.color,
    required this.highlighted,
    required this.handleRadius,
  });
  final ui.Image? image;
  final Rect rect;
  final List<Offset> points; // widget coordinates
  final Color color;
  final int? highlighted; // selected or dragged point
  final double handleRadius;

  @override
  void paint(Canvas canvas, Size size) {
    final img = image;
    if (img == null || rect.isEmpty) return;
    paintImage(canvas: canvas, rect: rect, image: img, fit: BoxFit.fill, filterQuality: FilterQuality.medium);
    if (points.isEmpty) return;
    final line = Paint()
      ..color = color
      ..strokeWidth = 3
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round;
    for (var i = 1; i < points.length; i++) {
      canvas.drawLine(points[i - 1], points[i], line);
    }
    // Handles: filled in the annotation colour with a white ring so they read on any water.
    final fill = Paint()..color = color;
    final ring = Paint()
      ..color = Colors.white
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2;
    for (var i = 0; i < points.length; i++) {
      final hi = i == highlighted;
      final r = hi ? handleRadius + 3 : handleRadius;
      canvas.drawCircle(points[i], r, hi ? (Paint()..color = Colors.white) : fill);
      canvas.drawCircle(points[i], r, hi ? (Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = 3) : ring);
    }
  }

  @override
  bool shouldRepaint(covariant _EditorPainter old) =>
      old.image != image ||
      old.rect != rect ||
      old.color != color ||
      old.highlighted != highlighted ||
      old.handleRadius != handleRadius ||
      !_same(old.points, points);

  static bool _same(List<Offset> a, List<Offset> b) {
    if (a.length != b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (a[i] != b[i]) return false;
    }
    return true;
  }
}

/// Circular magnifier: the image around [focus] (image px) at [scale] widget px per image px,
/// with the polyline and a crosshair, so the point under the finger stays visible.
class _LoupePainter extends CustomPainter {
  _LoupePainter({required this.image, required this.focus, required this.scale, required this.points, required this.color});
  final ui.Image image;
  final Offset focus;
  final double scale;
  final List<Offset> points; // image coordinates
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final r = size.width / 2;
    final c = Offset(r, r);
    final circle = Rect.fromCircle(center: c, radius: r);
    canvas.save();
    canvas.clipPath(Path()..addOval(circle));
    canvas.drawColor(Colors.black, BlendMode.src);
    final half = r / scale; // image px visible from centre to edge
    canvas.drawImageRect(
      image,
      Rect.fromCenter(center: focus, width: half * 2, height: half * 2),
      circle,
      Paint()..filterQuality = FilterQuality.medium,
    );
    Offset map(Offset p) => c + (p - focus) * scale;
    final line = Paint()
      ..color = color
      ..strokeWidth = 2
      ..style = PaintingStyle.stroke;
    for (var i = 1; i < points.length; i++) {
      canvas.drawLine(map(points[i - 1]), map(points[i]), line);
    }
    final cross = Paint()
      ..color = Colors.white
      ..strokeWidth = 1;
    canvas.drawLine(c - const Offset(10, 0), c - const Offset(3, 0), cross);
    canvas.drawLine(c + const Offset(3, 0), c + const Offset(10, 0), cross);
    canvas.drawLine(c - const Offset(0, 10), c - const Offset(0, 3), cross);
    canvas.drawLine(c + const Offset(0, 3), c + const Offset(0, 10), cross);
    canvas.restore();
    canvas.drawCircle(c, r - 1, Paint()
      ..color = Colors.white
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2);
  }

  @override
  bool shouldRepaint(covariant _LoupePainter old) =>
      old.image != image || old.focus != focus || old.scale != scale || old.color != color || old.points.length != points.length;
}
