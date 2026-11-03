// The video queue + worker (MainWindow.process_next_video / VideoProcessingWorker). Runs the
// native pipeline one video at a time; everything here is on the UI isolate and only ever
// receives small events (progress numbers, result structs). Pixels stay native: the live
// preview is a Flutter Texture the processing loop draws into.
import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/painting.dart' show Size;
import 'package:path/path.dart' as p;
import 'package:sharkeye_native/sharkeye_native.dart';

import 'experiment_utils.dart';
import 'paths.dart';

enum VideoState { pending, running, done, failed }

class ProcessingController extends ChangeNotifier {
  ProcessingController._() {
    final n = SharkeyeNative.instance;
    n.progress.listen(_onProgress);
    n.completed.listen(_onCompleted);
    n.errors.listen(_onError);
    n.previewDetections.listen(_onPreviewDetections);
  }
  static final ProcessingController instance = ProcessingController._();

  final _native = SharkeyeNative.instance;

  // --- run configuration
  List<String> _videos = const [];
  String _drone = '';
  double _altitude = 40;
  String _location = '';
  Map<String, double> _fovByPath = const {};
  double _confidence = 0.4;
  int _minFrames = 5;
  bool _exportFrames = true;

  // --- state
  bool _running = false;
  bool _cancelRequested = false;
  bool _indeterminate = true;
  String _status = '';
  double _progress = 0; // 0..1 over the whole queue
  double _videoFraction = 0;
  int _current = -1;
  int _tracks = 0; // all tracks across videos (the "Sharks detected" count on completion)
  int _sharks = 0; // significant tracks
  String _experimentDir = '';
  String _experimentId = '';
  String? _jobId;
  final Map<String, VideoState> _videoState = {};
  final List<VideoResult> results = [];
  final List<String> failures = [];
  /// Videos that finished, but with tracks that kept their box length because SAM did not run.
  final List<String> warnings = [];
  final Stopwatch _watch = Stopwatch();
  Timer? _ticker;
  int? _textureId;
  bool _firstFrameSeen = false;

  // --- callbacks (set by the Home page)
  void Function(String experimentDir, String experimentId, int tracks, String elapsedText)? onFinished;
  VoidCallback? onCancelled;

  bool get running => _running;
  bool get cancelRequested => _cancelRequested;
  bool get indeterminate => _indeterminate;
  String get status => _status;
  double get progress => _progress;
  int get currentIndex => _current;
  int get videoCount => _videos.length;
  String get currentVideo => (_current >= 0 && _current < _videos.length) ? p.basename(_videos[_current]) : '';
  int get sharksDetected => _sharks;
  int get tracksDetected => _tracks;
  String get experimentDir => _experimentDir;
  String get experimentId => _experimentId;
  Duration get elapsed => _watch.elapsed;
  String get elapsedClock => formatClock(_watch.elapsed);
  int? get previewTextureId => _textureId;
  /// Source size of the preview frame and its detections (cx, cy, w, h, conf in source px).
  Size previewFrameSize = Size.zero;
  List<List<double>> previewBoxes = const [];
  bool get previewHasFrame => _firstFrameSeen;
  VideoState stateOf(String path) => _videoState[path] ?? VideoState.pending;

  Future<List<VideoProbe>> probeVideos(List<String> paths) => _native.probeVideos(paths);

  /// results/<MMDDYYYY_HHMMSS>/ + experiment_note.txt seeded with the video names, then the
  /// first video starts. Returns false if a run is already active.
  Future<bool> start({
    required List<String> videos,
    required String drone,
    required double altitudeM,
    required String flightLocation,
    required Map<String, double> fovByPath,
    required double confidenceThreshold,
    required int minFrames,
    bool exportSharkFrames = true,
  }) async {
    if (_running || videos.isEmpty) return false;
    _videos = List<String>.from(videos);
    _drone = drone;
    _altitude = altitudeM;
    _location = flightLocation;
    _fovByPath = Map<String, double>.from(fovByPath);
    _confidence = confidenceThreshold;
    _minFrames = minFrames;
    _exportFrames = exportSharkFrames;

    _experimentId = experimentFolderName(DateTime.now());
    _experimentDir = p.join(Paths.resultsDir, _experimentId);
    Directory(_experimentDir).createSync(recursive: true);
    File(p.join(_experimentDir, 'experiment_note.txt'))
        .writeAsStringSync(_videos.map(p.basename).join(', '));
    // The Python app also creates these up front (false_positives is never populated).
    for (final d in ['frames', 'false_positives']) {
      Directory(p.join(_experimentDir, d)).createSync(recursive: true);
    }

    _running = true;
    _cancelRequested = false;
    _current = -1;
    _tracks = 0;
    _sharks = 0;
    _progress = 0;
    _videoFraction = 0;
    _indeterminate = true;
    _firstFrameSeen = false;
    _videoState
      ..clear()
      ..addEntries(_videos.map((v) => MapEntry(v, VideoState.pending)));
    results.clear();
    failures.clear();
    warnings.clear();
    _watch
      ..reset()
      ..start();
    _ticker?.cancel();
    _ticker = Timer.periodic(const Duration(seconds: 1), (_) => notifyListeners());
    _textureId ??= await _native.createPreviewTexture();
    _setStatus('Running Inference');
    debugPrint('[sharkeye] batch: ${_videos.length} video(s) -> $_experimentDir');
    notifyListeners();
    await _processNext();
    return true;
  }

  /// cancel_processing: stops the native run; the run folder is deleted once it stops.
  Future<void> cancel() async {
    if (!_running) return;
    _cancelRequested = true;
    _setStatus('Cancelling…');
    final job = _jobId;
    if (job != null) {
      await _native.cancel(job);
    } else {
      _finish();
    }
  }

  void _setStatus(String s) {
    if (_status == s) return;
    _status = s;
    notifyListeners();
  }

  Future<void> _processNext() async {
    _current++;
    if (_cancelRequested || _current >= _videos.length) {
      _finish();
      return;
    }
    final path = _videos[_current];
    _indeterminate = true;
    _videoFraction = 0;
    _firstFrameSeen = false;
    previewBoxes = const [];
    _videoState[path] = VideoState.running;
    _setStatus('Running Inference');
    debugPrint('[sharkeye] video ${_current + 1}/${_videos.length}: ${p.basename(path)}');
    notifyListeners();
    try {
      _jobId = await _native.start(ProcessRequest(
        videoPath: path,
        outputDir: _experimentDir,
        drone: DroneConfig(altitudeM: _altitude, fovRadians: _fovByPath[path] ?? 1.274090354, droneName: _drone),
        flightLocation: _location,
        confidenceThreshold: _confidence,
        minFrames: _minFrames,
        keyframeSampling: true,
        exportSharkFrames: _exportFrames,
      ));
    } catch (e) {
      _jobId = null;
      _videoState[path] = VideoState.failed;
      failures.add('${p.basename(path)}: $e');
      debugPrint('[sharkeye] ERROR starting ${p.basename(path)}: $e');
      await _processNext();
    }
  }

  void _onProgress(ProgressEvent e) {
    if (e.jobId != _jobId) return;
    _indeterminate = false;
    _firstFrameSeen = true;
    final frac = e.totalFrames > 0 ? e.currentFrame / e.totalFrames : 0.0;
    _videoFraction = frac.clamp(0.0, 1.0);
    // update_progress: a video is 90% of its slot; the last 10% is post-processing.
    _progress = ((_current + 0.9 * _videoFraction) / _videos.length).clamp(0.0, 1.0);
    if (e.status.startsWith('segmenting')) {
      _setStatus('Running Segmentation');
    } else if (e.status == 'done') {
      _setStatus('Saving Results');
    } else if (!_cancelRequested) {
      _setStatus('Running Inference');
    }
    notifyListeners();
  }

  void _onPreviewDetections(PreviewDetections d) {
    if (d.jobId != _jobId) return;
    _firstFrameSeen = true;
    previewFrameSize = Size(d.frameWidth.toDouble(), d.frameHeight.toDouble());
    final b = d.boxes;
    previewBoxes = [for (var i = 0; i + 4 < b.length; i += 5) b.sublist(i, i + 5)];
    notifyListeners();
  }

  void _onCompleted(VideoResult r) {
    if (r.jobId != _jobId) return;
    _jobId = null;
    final path = _videos[_current];
    if (!_cancelRequested) {
      results.add(r);
      _tracks += r.tracks.length;
      _sharks += r.tracks.where((t) => t.meetsThresholds).length;
      _videoState[path] = VideoState.done;
      final noMask = r.tracks.where((t) => t.meetsThresholds && t.maskPath == null).length;
      if (noMask > 0) {
        warnings.add('${p.basename(path)}: segmentation could not run for $noMask track(s), so '
            'their lengths are estimated from the bounding box.');
      }
      final timings = r.timingsMs.map((k, v) => MapEntry(k, '${(v / 1000).toStringAsFixed(1)}s'));
      debugPrint('[sharkeye] ${p.basename(path)} complete: ${r.tracks.length} track(s) | $timings');
    }
    _progress = ((_current + 1) / _videos.length).clamp(0.0, 1.0);
    notifyListeners();
    _processNext();
  }

  void _onError(({String jobId, String message}) e) {
    if (e.jobId != _jobId) return;
    _jobId = null;
    final path = _videos[_current];
    _videoState[path] = VideoState.failed;
    failures.add('${p.basename(path)}: ${e.message}');
    debugPrint('[sharkeye] ERROR on ${p.basename(path)}: ${e.message}');
    notifyListeners();
    _processNext();
  }

  void _finish() {
    _running = false;
    _ticker?.cancel();
    _ticker = null;
    _watch.stop();
    final wasCancelled = _cancelRequested;
    final tid = _textureId;
    _textureId = null;
    if (tid != null) _native.disposePreviewTexture(tid);
    if (wasCancelled) {
      try {
        Directory(_experimentDir).deleteSync(recursive: true); // cancel_processing deletes the run
      } catch (_) {}
      debugPrint('[sharkeye] processing cancelled');
      _setStatus('');
      for (final v in _videos) {
        _videoState[v] = VideoState.pending;
      }
      notifyListeners();
      onCancelled?.call();
      return;
    }
    _setStatus('Finalizing');
    _progress = 1;
    notifyListeners();
    final secs = _watch.elapsedMilliseconds / 1000.0;
    debugPrint('[sharkeye] batch done in ${secs.toStringAsFixed(1)}s: '
        '${results.length}/${_videos.length} video(s) succeeded, $_tracks track(s)');
    onFinished?.call(_experimentDir, _experimentId, _tracks, formatElapsed(secs));
  }
}
