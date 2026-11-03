// Review clip player (FramePlayer + _JpegFrameSequence): the shark_frames/<video>_<id>/
// JPEGs are kept as files and decoded on demand with a very small cache + one-ahead prefetch.
// Decoded images are native memory the Dart GC can't see, so they are disposed explicitly as soon
// as they leave the cache: at 10 fps a 1080p clip decodes 83 MB per second.
// Boxes, confidence and the SAM mask are drawn at paint time, never baked into the pixels,
// so they can be toggled and recolored live. Three backends: "frames" (clip), "static"
// (short clips below playback_min_frames, or a still fallback) and "empty".
import 'dart:async';
import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';

import '../core/results_store.dart';

enum PlaybackMode { frames, static, empty }

/// Clips are written at 10 fps (encode_track_clips), so one frame per 100 ms is 1x.
const baseIntervalMs = 100;

/// On-screen frame, the next one, and the one before it for stepping back. 8 MB each at 1080p.
const _maxCachedFrames = 3;

/// Masks and stills are written at source resolution (63 MB decoded at 5.3K). The clip frames they
/// sit beside are at most 1080p, so they are decoded to match.
const _maxStillLongSide = 1920;

/// Legacy GIFs have no per-frame files, so every frame stays decoded while the clip is open: 100
/// frames at this size hold about 90 MB, against 830 MB at 1080p.
const _maxGifLongSide = 640;

/// Decode an image file, shrinking it if a long side limit is given and it is larger. Null if the
/// file can't be read. The caller owns the returned image and must dispose it.
Future<ui.Image?> _decodeImageFile(String path, {int? maxLongSide}) async {
  ui.ImmutableBuffer? buffer;
  ui.ImageDescriptor? descriptor;
  ui.Codec? codec;
  try {
    buffer = await ui.ImmutableBuffer.fromFilePath(path);
    descriptor = await ui.ImageDescriptor.encoded(buffer);
    final (w, h) = _fitLongSide(descriptor.width, descriptor.height, maxLongSide);
    codec = await descriptor.instantiateCodec(targetWidth: w, targetHeight: h);
    return (await codec.getNextFrame()).image;
  } catch (_) {
    return null;
  } finally {
    codec?.dispose();
    descriptor?.dispose();
    buffer?.dispose();
  }
}

(int, int) _fitLongSide(int w, int h, int? maxLongSide) {
  final long = w > h ? w : h;
  if (maxLongSide == null || long <= maxLongSide) return (w, h);
  return ((w * maxLongSide / long).round().clamp(1, w), (h * maxLongSide / long).round().clamp(1, h));
}

/// Pixel size of an image file from its header, without decoding it. Null if it can't be read.
Future<(int, int)?> imageFileSize(String path) async {
  ui.ImmutableBuffer? buffer;
  ui.ImageDescriptor? descriptor;
  try {
    buffer = await ui.ImmutableBuffer.fromFilePath(path);
    descriptor = await ui.ImageDescriptor.encoded(buffer);
    return (descriptor.width, descriptor.height);
  } catch (_) {
    return null;
  } finally {
    descriptor?.dispose();
    buffer?.dispose();
  }
}

class FramePlayerController extends ChangeNotifier with WidgetsBindingObserver {
  FramePlayerController() {
    WidgetsBinding.instance.addObserver(this);
  }

  List<ClipFrame> _frames = const [];
  int _index = 0;
  double _speed = 1.0;
  Timer? _timer;
  int _frameWidth = 0, _frameHeight = 0;
  int? _longestIndex;
  ui.Image? _current;
  int _currentIndex = -1;
  final Map<int, ui.Image> _cache = {}; // insertion order is least to most recently used
  int _generation = 0;
  Future<void>? _prefetch;

  ui.Image? _static;
  int? _staticFrameIndex; // which clip frame the still shows (short clips)
  String? _message;

  String? _maskPath; // decoded the first time the mask is shown
  ui.Image? _mask;
  bool _showMask = false;
  bool showBoxes = true;
  bool showConfidence = true;
  Color boxColor = const Color(0xFFFF601F);

  PlaybackMode get mode {
    if (_static != null && (!_playableOverride || _frames.isEmpty)) return PlaybackMode.static;
    return _frames.isNotEmpty ? PlaybackMode.frames : PlaybackMode.empty;
  }
  int get count => _frames.length;
  int get index => _index;
  bool get isPlaying => _timer != null;
  double get speed => _speed;
  int? get longestIndex => _longestIndex;
  String? get message => _message;
  bool get hasMask => _maskPath != null && _longestIndex != null;
  bool get maskVisible => _showMask;
  bool get showingMask => _showMask && _mask != null && mode == PlaybackMode.frames && _index == _longestIndex;
  ui.Image? get currentImage => mode == PlaybackMode.static ? _static : _current;
  ui.Image? get maskImage => _mask;

  /// Native frame size for aspect fitting (the clip's, or the still's).
  Size? get contentSize {
    if (mode == PlaybackMode.frames) {
      if (_frameWidth > 0 && _frameHeight > 0) return Size(_frameWidth.toDouble(), _frameHeight.toDouble());
      final img = _current;
      if (img != null) return Size(img.width.toDouble(), img.height.toDouble());
      return null;
    }
    final s = _static;
    if (s != null) return Size(s.width.toDouble(), s.height.toDouble());
    return null;
  }

  /// The box to draw for the frame on screen (normalized cx, cy, w, h + confidence).
  ClipFrame? get currentBox {
    if (mode == PlaybackMode.frames && _index < _frames.length) return _frames[_index].hasBox ? _frames[_index] : null;
    if (mode == PlaybackMode.static && _staticFrameIndex != null && _staticFrameIndex! < _frames.length) {
      final f = _frames[_staticFrameIndex!];
      return f.hasBox ? f : null;
    }
    return null;
  }

  // --- loading -----------------------------------------------------------------------------

  Future<void> clear() async {
    _stopTimer();
    _generation++;
    _frames = const [];
    _index = 0;
    _current = null;
    _currentIndex = -1;
    _releaseImages();
    _staticFrameIndex = null;
    _message = null;
    _maskPath = null;
    _showMask = false;
    _longestIndex = null;
    _playableOverride = true;
    notifyListeners();
  }

  /// Dispose every decoded image. Painters drop theirs on the rebuild that follows, before any
  /// repaint, and pictures already drawn keep their own reference to the pixels.
  void _releaseImages() {
    // A set, because a GIF's still can also be one of its frames.
    final images = <ui.Image>{..._cache.values, ..._gifImages, if (_static != null) _static!, if (_mask != null) _mask!};
    _cache.clear();
    _gifImages = const [];
    _static = null;
    _mask = null;
    for (final image in images) {
      image.dispose();
    }
  }

  void showText(String message) {
    clear();
    _message = message;
    notifyListeners();
  }

  /// set_video: play the JPEG sequence; clips shorter than playbackMinFrames show their
  /// centre frame as a still (jittery otherwise). The mask is preloaded for the toggle.
  Future<void> loadClip(Clip clip, {String? maskPath, required int playbackMinFrames, bool autoplay = true}) async {
    await clear();
    final gen = _generation;
    _frames = clip.frames;
    _frameWidth = clip.frameWidth;
    _frameHeight = clip.frameHeight;
    _longestIndex = clip.longestIndex;
    if (maskPath != null && File(maskPath).existsSync()) _maskPath = maskPath;
    if (_frames.isEmpty) {
      _message = 'Clip not found or empty';
      notifyListeners();
      return;
    }
    if (_frames.length < playbackMinFrames) {
      final mid = _frames.length ~/ 2;
      final img = await _decodeFile(_frames[mid].path);
      if (gen != _generation) {
        img?.dispose();
        return;
      }
      _staticFrameIndex = mid;
      _static = img;
      // Static mode, but the frames stay so the still can draw its box.
      _playableOverride = false;
      notifyListeners();
      return;
    }
    _playableOverride = true;
    await _show(0);
    if (gen != _generation) return;
    if (autoplay) play();
  }

  /// A clip is playable only when it has frames AND was not demoted to a still.
  bool _playableOverride = true;

  @override
  // ignore: unnecessary_overrides
  void notifyListeners() => super.notifyListeners();

  /// Legacy tracking_gifs/*.gif clips (QMovie path): decoded through the image codec.
  Future<void> loadGif(String path, {required int playbackMinFrames, bool autoplay = true}) async {
    await clear();
    final gen = _generation;
    try {
      final images = await _decodeGifFrames(path);
      if (gen != _generation) {
        for (final image in images) {
          image.dispose();
        }
        return;
      }
      if (images.isEmpty) {
        _message = 'Clip not found or empty:\n${path.split(Platform.pathSeparator).last}';
      } else if (images.length < playbackMinFrames) {
        final mid = images.length ~/ 2;
        _static = images[mid];
        for (var i = 0; i < images.length; i++) {
          if (i != mid) images[i].dispose();
        }
      } else {
        _gifImages = images;
        _frames = [for (var i = 0; i < images.length; i++) ClipFrame(path: '')];
        _frameWidth = images.first.width;
        _frameHeight = images.first.height;
        _playableOverride = true;
        _current = images.first;
        _currentIndex = 0;
        if (autoplay) play();
      }
    } catch (e) {
      _message = 'Could not decode clip:\n$e';
    }
    notifyListeners();
  }

  List<ui.Image> _gifImages = const [];

  static Future<List<ui.Image>> _decodeGifFrames(String path) async {
    final buffer = await ui.ImmutableBuffer.fromFilePath(path);
    final descriptor = await ui.ImageDescriptor.encoded(buffer);
    final (w, h) = _fitLongSide(descriptor.width, descriptor.height, _maxGifLongSide);
    final codec = await descriptor.instantiateCodec(targetWidth: w, targetHeight: h);
    try {
      return [for (var i = 0; i < codec.frameCount; i++) (await codec.getNextFrame()).image];
    } finally {
      codec.dispose();
      descriptor.dispose();
      buffer.dispose();
    }
  }

  /// set_static_pixmap: show a still (e.g. frames/<video>_<id>.jpg when no clip exists).
  Future<void> loadStill(String path, {String? message}) async {
    await clear();
    final gen = _generation;
    final img = File(path).existsSync() ? await _decodeImageFile(path, maxLongSide: _maxStillLongSide) : null;
    if (gen != _generation) {
      img?.dispose();
      return;
    }
    _static = img;
    _message = img == null ? (message ?? 'Video not found') : message;
    notifyListeners();
  }

  // --- playback ----------------------------------------------------------------------------

  void setSpeed(double multiplier) {
    _speed = multiplier <= 0 ? 1.0 : multiplier;
    if (isPlaying) {
      _stopTimer();
      _startTimer();
    }
  }

  void play() {
    if (mode != PlaybackMode.frames || !_playableOverride || isPlaying) return;
    _startTimer();
    notifyListeners();
  }

  void pause() {
    if (!isPlaying) return;
    _stopTimer();
    notifyListeners();
  }

  void togglePlayPause() => isPlaying ? pause() : play();

  void seek(int i) {
    if (mode != PlaybackMode.frames || _frames.isEmpty) return;
    _show(i.clamp(0, _frames.length - 1));
  }

  void step(int delta) {
    pause();
    seek(_index + delta);
  }

  /// Toggle the mask overlay: when enabling, pause and seek to the mask's frame so it is
  /// actually on screen; the scrubber/media controls remain usable throughout.
  void setMaskVisible(bool visible) {
    _showMask = visible;
    if (visible && _longestIndex != null && mode == PlaybackMode.frames) {
      pause();
      seek(_longestIndex!);
    }
    if (visible && _mask == null && _maskPath != null) _loadMask();
    notifyListeners();
  }

  Future<void> _loadMask() async {
    final gen = _generation;
    final mask = await _decodeImageFile(_maskPath!, maxLongSide: _maxStillLongSide);
    if (gen != _generation || _mask != null) {
      mask?.dispose();
      return;
    }
    _mask = mask;
    notifyListeners();
  }

  /// The system is short on memory: keep only what's on screen.
  @override
  void didHaveMemoryPressure() {
    for (final index in _cache.keys.toList()) {
      if (index != _currentIndex) _cache.remove(index)?.dispose();
    }
  }

  /// JPEG bytes of the frame on screen (for the line editor), or null.
  Uint8List? currentFrameBytes() {
    if (mode == PlaybackMode.frames && _index < _frames.length && _frames[_index].path.isNotEmpty) {
      return File(_frames[_index].path).readAsBytesSync();
    }
    return null;
  }

  void _startTimer() {
    _timer = Timer.periodic(Duration(milliseconds: (baseIntervalMs / _speed).round().clamp(1, 100000)), (_) => _next());
  }

  void _stopTimer() {
    _timer?.cancel();
    _timer = null;
  }

  void _next() {
    if (_frames.isEmpty) {
      _stopTimer();
      return;
    }
    _show((_index + 1) % _frames.length);
  }

  Future<void> _show(int i) async {
    if (i < 0 || i >= _frames.length) return;
    _index = i;
    if (_gifImages.isNotEmpty) {
      _current = _gifImages[i];
      _currentIndex = i;
      notifyListeners();
      return;
    }
    final gen = _generation;
    final cached = _cache.remove(i);
    if (cached != null) {
      _cache[i] = cached; // now the most recently used
      _current = cached;
      _currentIndex = i;
      notifyListeners();
    } else {
      final img = await _decodeFile(_frames[i].path);
      if (img == null) return;
      if (gen != _generation) {
        img.dispose();
        return;
      }
      _remember(i, img);
      if (_index == i) {
        _current = img;
        _currentIndex = i;
        notifyListeners();
      }
    }
    // One-ahead prefetch keeps playback from showing a blank between frames.
    final next = (i + 1) % _frames.length;
    if (!_cache.containsKey(next) && _prefetch == null) {
      _prefetch = _decodeFile(_frames[next].path).then((img) {
        if (gen == _generation && img != null) {
          _remember(next, img);
        } else {
          img?.dispose();
        }
        _prefetch = null;
      });
    }
  }

  void _remember(int i, ui.Image img) {
    _cache.remove(i)?.dispose(); // two decodes of one frame can race; the on-screen one is replaced
    _cache[i] = img;
    if (_currentIndex == i) {
      _current = img;
      notifyListeners(); // the old image is gone, so no painter may keep it
    }
    while (_cache.length > _maxCachedFrames) {
      final oldest = _cache.keys.firstWhere((k) => k != _currentIndex && k != i, orElse: () => -1);
      if (oldest < 0) break;
      _cache.remove(oldest)!.dispose();
    }
  }

  static Future<ui.Image?> _decodeFile(String path) => _decodeImageFile(path);

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _stopTimer();
    _generation++; // decodes still running dispose their results
    _current = null;
    _releaseImages();
    super.dispose();
  }
}

/// KeepAspectRatio-centered rect of `content` inside `box` (FramePlayer.content_rect).
Rect fitRect(Size content, Size box) {
  if (content.isEmpty || box.isEmpty) return Rect.zero;
  final s = (box.width / content.width).clamp(0.0, box.height / content.height);
  final scale = s < box.height / content.height ? s : box.height / content.height;
  final w = content.width * scale, h = content.height * scale;
  return Rect.fromLTWH((box.width - w) / 2, (box.height - h) / 2, w, h);
}

class FramePlayerView extends StatelessWidget {
  const FramePlayerView({super.key, required this.controller});
  final FramePlayerController controller;

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: controller,
      builder: (context, _) {
        final c = controller;
        final image = c.showingMask ? c.maskImage : c.currentImage;
        return ClipRect(
          child: Stack(fit: StackFit.expand, children: [
            const ColoredBox(color: Colors.black),
            if (image != null)
              CustomPaint(
                painter: _FramePainter(
                  image: image,
                  box: c.showingMask ? null : c.currentBox,
                  showBoxes: c.showBoxes,
                  showConfidence: c.showConfidence,
                  boxColor: c.boxColor,
                  frameSize: c.contentSize ?? Size(image.width.toDouble(), image.height.toDouble()),
                ),
              ),
            if (c.message != null && image == null)
              Center(child: Text(c.message!, textAlign: TextAlign.center, style: const TextStyle(color: Colors.white))),
          ]),
        );
      },
    );
  }
}

class _FramePainter extends CustomPainter {
  _FramePainter({
    required this.image,
    required this.box,
    required this.showBoxes,
    required this.showConfidence,
    required this.boxColor,
    required this.frameSize,
  });
  final ui.Image image;
  final ClipFrame? box;
  final bool showBoxes;
  final bool showConfidence;
  final Color boxColor;
  final Size frameSize;

  @override
  void paint(Canvas canvas, Size size) {
    final dst = fitRect(Size(image.width.toDouble(), image.height.toDouble()), size);
    if (dst.isEmpty) return;
    paintImage(canvas: canvas, rect: dst, image: image, fit: BoxFit.fill, filterQuality: FilterQuality.medium);
    final b = box;
    if (b == null || !showBoxes) return;
    // _paint_box_overlay: normalized coords -> displayed rect.
    final rx = dst.left + (b.cx! - b.w! / 2) * dst.width;
    final ry = dst.top + (b.cy! - b.h! / 2) * dst.height;
    final rect = Rect.fromLTWH(rx, ry, b.w! * dst.width, b.h! * dst.height);
    final minSide = dst.width < dst.height ? dst.width : dst.height;
    final pen = Paint()
      ..color = boxColor
      ..style = PaintingStyle.stroke
      ..strokeWidth = (minSide / 250).roundToDouble().clamp(2.0, 100.0);
    canvas.drawRect(rect, pen);
    if (showConfidence && b.conf != null) {
      final tp = TextPainter(
        text: TextSpan(
          text: b.conf!.toStringAsFixed(2),
          style: TextStyle(color: boxColor, fontSize: (minSide / 45).roundToDouble().clamp(9.0, 200.0), fontWeight: FontWeight.w600),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      final y = (ry - 5 - tp.height).clamp(dst.top, double.infinity);
      tp.paint(canvas, Offset(rx, y));
    }
  }

  @override
  bool shouldRepaint(covariant _FramePainter old) =>
      old.image != image || old.box != box || old.showBoxes != showBoxes || old.showConfidence != showConfidence || old.boxColor != boxColor;
}
