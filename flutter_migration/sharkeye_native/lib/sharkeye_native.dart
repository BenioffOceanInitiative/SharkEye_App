// Thin Dart facade over the Pigeon-generated API. This is the only
// thing the app imports; it turns the native callback interface into Dart Streams.
import 'dart:async';

import 'package:flutter/foundation.dart';

import 'src/messages.g.dart';

export 'src/messages.g.dart'
    show DroneConfig, ProcessRequest, ProgressEvent, TrackSummary, VideoResult, VideoProbe, PreviewDetections;

class SharkeyeNative implements SharkeyeEventsApi {
  SharkeyeNative._() {
    SharkeyeEventsApi.setUp(this); // route native -> Dart calls into this object
  }
  static final SharkeyeNative instance = SharkeyeNative._();

  final SharkeyeHostApi _host = SharkeyeHostApi();

  final _progress = StreamController<ProgressEvent>.broadcast();
  final _completed = StreamController<VideoResult>.broadcast();
  final _errors = StreamController<({String jobId, String message})>.broadcast();
  final _logs = StreamController<String>.broadcast();
  final _previewDetections = StreamController<PreviewDetections>.broadcast();

  Stream<ProgressEvent> get progress => _progress.stream;
  Stream<VideoResult> get completed => _completed.stream;
  Stream<({String jobId, String message})> get errors => _errors.stream;
  Stream<String> get logs => _logs.stream;
  Stream<PreviewDetections> get previewDetections => _previewDetections.stream;

  Future<void> loadModels({
    required String detectorOnnx,
    required String samEncoderOnnx,
    required String samDecoderOnnx,
  }) =>
      _host.loadModels(detectorOnnx, samEncoderOnnx, samDecoderOnnx);

  Future<List<VideoProbe>> probeVideos(List<String> paths) => _host.probeVideos(paths);
  Future<String> start(ProcessRequest request) => _host.startProcessing(request);
  Future<void> cancel(String jobId) => _host.cancel(jobId);
  Future<int> extractClipFrames(String videoPath, String outDir, {int maxWidth = 1920, int maxHeight = 1080}) =>
      _host.extractClipFrames(videoPath, outDir, maxWidth, maxHeight);
  Future<Map<String, String>> loadPreferences(String organization, String application) async =>
      (await _host.loadPreferences(organization, application)).map((k, v) => MapEntry(k, v));
  Future<void> setPreference(String organization, String application, String key, String? value) =>
      _host.setPreference(organization, application, key, value);
  Future<int> createPreviewTexture() => _host.createPreviewTexture();
  Future<void> disposePreviewTexture(int id) => _host.disposePreviewTexture(id);

  // --- SharkeyeEventsApi (called by native on the platform thread) ---
  @override
  void onProgress(ProgressEvent event) => _progress.add(event);

  @override
  void onVideoComplete(VideoResult result) => _completed.add(result);

  @override
  void onPreviewDetections(PreviewDetections detections) => _previewDetections.add(detections);

  @override
  void onError(String jobId, String message) =>
      _errors.add((jobId: jobId, message: message));

  /// Native log lines are printed straight to the `flutter run` console (debugPrint is
  /// throttled so a burst can't drop lines) and also exposed as a stream for an in-app log.
  @override
  void onLog(String message) {
    debugPrint('[native] $message');
    _logs.add(message);
  }
}
