// Pigeon schema: the single source of truth for the Dart <-> native
// boundary. `dart run pigeon --input pigeons/sharkeye_api.dart` generates type-safe glue for
// Dart, Swift (iOS + macOS share it) and C++ (Windows), so nobody hand-writes MethodChannel
// string keys / map decoding on three platforms.
//
// Design rule for performance: NOTHING here carries pixels. Frames stay native; only
// control calls, throttled progress, and small result structs cross the channel. Live
// preview goes through a Flutter Texture (see createPreviewTexture), not through messages.
import 'package:pigeon/pigeon.dart';

@ConfigurePigeon(PigeonOptions(
  dartOut: 'lib/src/messages.g.dart',
  swiftOut: 'darwin/Classes/Messages.g.swift',
  cppHeaderOut: 'windows/messages.g.h',
  cppSourceOut: 'windows/messages.g.cpp',
  cppOptions: CppOptions(namespace: 'sharkeye'),
))

/// Per-video camera geometry (replaces resolve_fov_radians + the altitude field).
class DroneConfig {
  DroneConfig({required this.altitudeM, required this.fovRadians, required this.droneName});
  double altitudeM;
  double fovRadians;
  String droneName;
}

class ProcessRequest {
  ProcessRequest({
    required this.videoPath,
    required this.outputDir,
    required this.drone,
    required this.flightLocation,
    required this.confidenceThreshold,
    required this.minFrames,
    required this.keyframeSampling,
    required this.exportSharkFrames,
  });
  String videoPath;
  String outputDir; // results/<MMDDYYYY_HHMMSS>/
  DroneConfig drone;
  String flightLocation;
  double confidenceThreshold;
  int minFrames;
  bool keyframeSampling; // SHARKEYE_KEYFRAME_SAMPLING equivalent
  /// Write shark_frames/<video>_<id>/ (review clip + YOLO training export).
  bool exportSharkFrames;
}

/// Result of opening a video with the platform decoder (start_processing's resolution check).
class VideoProbe {
  VideoProbe({
    required this.path,
    required this.ok,
    required this.width,
    required this.height,
    required this.fps,
    required this.frames,
    this.error,
  });
  String path;
  bool ok;
  int width;
  int height;
  double fps;
  int frames;
  String? error;
}

/// Throttled native-side (~4 Hz), so this is a handful of messages per second at most.
class ProgressEvent {
  ProgressEvent({
    required this.jobId,
    required this.framesSampled,
    required this.currentFrame,
    required this.totalFrames,
    required this.uniqueSharks,
    required this.status,
  });
  String jobId;
  int framesSampled;
  int currentFrame;
  int totalFrames;
  int uniqueSharks;
  String status; // "scan" | "dense" | "segmenting track i/n" | "done"
}

/// One row of detection_results/<video>.mp4.csv, already written to disk natively.
class TrackSummary {
  TrackSummary({
    required this.trackId,
    required this.lengthFt,
    required this.bestConfidence,
    required this.averageConfidence,
    required this.detections,
    required this.bestTimestampMs,
    required this.meetsThresholds,
    required this.framePath,
    required this.boundingBoxPath,
    this.maskPath,
    this.clipDir,
  });
  int trackId;
  double lengthFt;
  double bestConfidence;
  double averageConfidence;
  int detections;
  int bestTimestampMs;
  bool meetsThresholds;
  String framePath;
  String boundingBoxPath;
  String? maskPath; // only significant tracks get a SAM mask
  String? clipDir; // shark_frames/<video>_<id>, when exported
}

class VideoResult {
  VideoResult({
    required this.jobId,
    required this.videoPath,
    required this.csvPath,
    required this.tracks,
    required this.timingsMs,
  });
  String jobId;
  String videoPath;
  String csvPath;
  List<TrackSummary> tracks;
  Map<String, double> timingsMs; // decode / detect / track / segment / write
}

/// The detections on the most recent preview frame (pushed alongside the Texture frame).
class PreviewDetections {
  PreviewDetections({required this.jobId, required this.frameWidth, required this.frameHeight, required this.boxes});
  String jobId;
  int frameWidth;
  int frameHeight;
  /// Flattened [cx, cy, w, h, conf] per detection, in source pixels.
  List<double> boxes;
}

/// Dart -> native.
@HostApi()
abstract class SharkeyeHostApi {
  /// Builds ONNX Runtime sessions (CoreML EP on Apple, DirectML EP on Windows) and runs a
  /// warm-up inference — the equivalent of MainWindow.setup_model().
  @async
  void loadModels(String detectorOnnx, String samEncoderOnnx, String samDecoderOnnx);

  /// Opens each file with the platform decoder and reports its geometry (no decoding).
  @async
  List<VideoProbe> probeVideos(List<String> paths);

  /// Starts processing on a native background thread and returns a job id immediately.
  String startProcessing(ProcessRequest request);

  void cancel(String jobId);

  /// Decodes every frame of a (legacy tracking_gifs/*.mp4) clip into outDir/frame_NNNN.jpg,
  /// downscaled to fit maxWidth x maxHeight. Returns the number of frames written.
  @async
  int extractClipFrames(String videoPath, String outDir, int maxWidth, int maxHeight);

  /// QSettings("BOSL", "SharkEye_App") storage shared with the Python and Qt apps:
  /// CFPreferences domain com.bosl.SharkEye_App on Apple, HKCU\Software\BOSL\SharkEye_App
  /// on Windows. Every value is returned as a string (QSettings string encodings).
  Map<String, String> loadPreferences(String organization, String application);
  /// value == null removes the key.
  void setPreference(String organization, String application, String key, String? value);

  /// Registers a native texture the processing loop draws preview frames into.
  /// Returns the Flutter texture id for a `Texture(textureId: ...)` widget.
  int createPreviewTexture();
  void disposePreviewTexture(int textureId);
}

/// Native -> Dart. Generated as a class native code calls (always on the platform thread).
@FlutterApi()
abstract class SharkeyeEventsApi {
  void onProgress(ProgressEvent event);
  void onVideoComplete(VideoResult result);
  void onError(String jobId, String message);
  void onPreviewDetections(PreviewDetections detections);

  /// Human-readable native log line (timings, sampler mode switches, SAM steps). The Dart
  /// side prints these, so they show up in the `flutter run` console on every platform.
  void onLog(String message);
}
