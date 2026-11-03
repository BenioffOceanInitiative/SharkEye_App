// The Flutter plugin entry point for BOTH iOS (iPad) and macOS.
// Implements the Pigeon-generated SharkeyeHostApi protocol.
#if os(iOS)
import Flutter
import UIKit
#else
import FlutterMacOS
import AppKit
#endif
import CoreVideo

public class SharkeyeNativePlugin: NSObject, FlutterPlugin, SharkeyeHostApi {
  private let engine = SKEngine()
  private let events: SharkeyeEventsApi
  private let textures: FlutterTextureRegistry
  private var preview: PreviewTexture?

  /// One video at a time, like the QThread + video_queue in the Python app.
  private let workQueue = DispatchQueue(label: "org.bosl.sharkeye.inference", qos: .userInitiated)
  /// Probing opens files with AVFoundation; keep it off the inference queue so a probe
  /// never waits behind a running video.
  private let probeQueue = DispatchQueue(label: "org.bosl.sharkeye.probe", qos: .userInitiated)

  init(messenger: FlutterBinaryMessenger, textures: FlutterTextureRegistry) {
    self.events = SharkeyeEventsApi(binaryMessenger: messenger)
    self.textures = textures
    super.init()
    engine.log = { [weak self] line in self?.log(line) }
  }

  /// Native log line -> Xcode console (NSLog) AND the Dart side (printed in `flutter run`).
  private func log(_ line: String) {
    NSLog("[SharkEye] %@", line)
    DispatchQueue.main.async { self.events.onLog(message: line) { _ in } }
  }

  public static func register(with registrar: FlutterPluginRegistrar) {
    #if os(iOS)
    let messenger = registrar.messenger()
    let textures = registrar.textures()
    #else
    let messenger = registrar.messenger
    let textures = registrar.textures
    #endif
    let plugin = SharkeyeNativePlugin(messenger: messenger, textures: textures)
    SharkeyeHostApiSetup.setUp(binaryMessenger: messenger, api: plugin)
  }

  // MARK: - SharkeyeHostApi

  func loadModels(detectorOnnx: String, samEncoderOnnx: String, samDecoderOnnx: String,
                  completion: @escaping (Result<Void, Error>) -> Void) {
    workQueue.async { [engine] in
      do {
        try engine.loadDetector(detectorOnnx, samEncoder: samEncoderOnnx, samDecoder: samDecoderOnnx)
        DispatchQueue.main.async { completion(.success(())) }
      } catch {
        DispatchQueue.main.async { completion(.failure(error)) }
      }
    }
  }

  func probeVideos(paths: [String], completion: @escaping (Result<[VideoProbe], Error>) -> Void) {
    probeQueue.async {
      let probes = paths.map { path -> VideoProbe in
        let p = SKEngine.probe(path)
        return VideoProbe(path: p.path, ok: p.ok, width: Int64(p.width), height: Int64(p.height),
                          fps: p.fps, frames: Int64(p.frames), error: p.error)
      }
      DispatchQueue.main.async { completion(.success(probes)) }
    }
  }

  func startProcessing(request: ProcessRequest) throws -> String {
    let jobId = UUID().uuidString
    let config = SKRunConfig()
    config.videoPath = request.videoPath
    config.outputDir = request.outputDir
    config.droneName = request.drone.droneName
    config.flightLocation = request.flightLocation
    config.altitudeM = request.drone.altitudeM
    config.fovRadians = request.drone.fovRadians
    config.confidenceThreshold = request.confidenceThreshold
    config.minFrames = Int(request.minFrames)
    config.exportSharkFrames = request.exportSharkFrames

    #if os(iOS)
    ProcessingKeepAlive.shared.begin(jobId: jobId, onExpire: { [engine] in engine.cancel() })
    #endif

    workQueue.async { [weak self] in
      guard let self else { return }
      do {
        let result = try self.engine.run(
          config,
          progress: { sampled, current, total, sharks, status in
            // Worker thread -> platform thread. Pigeon/Flutter APIs are main-thread only.
            let event = ProgressEvent(jobId: jobId, framesSampled: sampled, currentFrame: current,
                                      totalFrames: total, uniqueSharks: Int64(sharks), status: status)
            #if os(iOS)
            ProcessingKeepAlive.shared.update(fraction: total > 0 ? Double(current) / Double(total) : 0)
            #endif
            DispatchQueue.main.async { self.events.onProgress(event: event) { _ in } }
          },
          preview: { pixelBuffer in
            // No copy, no channel message: hand the decoder's IOSurface to the texture.
            self.preview?.push(pixelBuffer)
          },
          detections: { width, height, boxes in
            let d = PreviewDetections(jobId: jobId, frameWidth: Int64(width), frameHeight: Int64(height),
                                      boxes: boxes.map { $0.doubleValue })
            DispatchQueue.main.async { self.events.onPreviewDetections(detections: d) { _ in } }
          })
        let tracks = result.tracks.map {
          TrackSummary(trackId: Int64($0.trackId), lengthFt: $0.lengthFt,
                       bestConfidence: $0.bestConfidence, averageConfidence: $0.averageConfidence,
                       detections: Int64($0.detections), bestTimestampMs: Int64($0.bestTimestampMs),
                       meetsThresholds: $0.significant, framePath: $0.framePath,
                       boundingBoxPath: $0.boundingBoxPath, maskPath: $0.maskPath, clipDir: $0.clipDir)
        }
        let video = VideoResult(jobId: jobId, videoPath: request.videoPath, csvPath: result.csvPath,
                                tracks: tracks, timingsMs: result.timingsMs.mapValues { $0.doubleValue })
        DispatchQueue.main.async { self.events.onVideoComplete(result: video) { _ in } }
      } catch {
        DispatchQueue.main.async {
          self.events.onError(jobId: jobId, message: error.localizedDescription) { _ in }
        }
      }
      #if os(iOS)
      ProcessingKeepAlive.shared.end(jobId: jobId)
      #endif
    }
    return jobId
  }

  func extractClipFrames(videoPath: String, outDir: String, maxWidth: Int64, maxHeight: Int64,
                         completion: @escaping (Result<Int64, Error>) -> Void) {
    probeQueue.async {
      var error: NSError?
      let n = SKEngine.extractClipFrames(videoPath, outDir: outDir, maxWidth: Int(maxWidth),
                                         maxHeight: Int(maxHeight), error: &error)
      DispatchQueue.main.async {
        if n < 0 {
          completion(.failure(error ?? NSError(domain: "SharkEye", code: 3, userInfo: [NSLocalizedDescriptionKey: "decode failed"])))
        } else {
          completion(.success(Int64(n)))
        }
      }
    }
  }

  /// QSettings' CFPreferences application id: QSettings("BOSL", "SharkEye_App") ->
  /// com.bosl.SharkEye_App (~/Library/Preferences/com.bosl.SharkEye_App.plist).
  private static func preferencesDomain(_ organization: String, _ application: String) -> CFString {
    let org = organization.lowercased()
    let reversed = org.contains(".") ? org.split(separator: ".").reversed().joined(separator: ".") : "com.\(org)"
    return "\(reversed).\(application)" as CFString
  }

  /// QSettings stores what each app wrote: strings from Python, sometimes numbers/bools from
  /// Qt. Everything is handed to Dart as the string QSettings.value() would return.
  private static func preferenceString(_ value: CFPropertyList) -> String? {
    let typeId = CFGetTypeID(value)
    if typeId == CFBooleanGetTypeID() { return CFBooleanGetValue((value as! CFBoolean)) ? "true" : "false" }
    if let s = value as? String { return s }
    if let n = value as? NSNumber { return n.stringValue }
    return nil
  }

  func loadPreferences(organization: String, application: String) throws -> [String: String] {
    let domain = Self.preferencesDomain(organization, application)
    CFPreferencesAppSynchronize(domain)
    guard let keys = CFPreferencesCopyKeyList(domain, kCFPreferencesCurrentUser, kCFPreferencesAnyHost) as? [String]
    else { return [:] }
    var out: [String: String] = [:]
    for key in keys {
      if let v = CFPreferencesCopyAppValue(key as CFString, domain), let s = Self.preferenceString(v) { out[key] = s }
    }
    return out
  }

  func setPreference(organization: String, application: String, key: String, value: String?) throws {
    let domain = Self.preferencesDomain(organization, application)
    CFPreferencesSetAppValue(key as CFString, value as CFString?, domain)
    CFPreferencesAppSynchronize(domain)
  }

  func cancel(jobId: String) throws {
    engine.cancel()
  }

  func createPreviewTexture() throws -> Int64 {
    let texture = PreviewTexture(registry: textures)
    preview = texture
    return texture.textureId
  }

  func disposePreviewTexture(textureId: Int64) throws {
    textures.unregisterTexture(textureId)
    if preview?.textureId == textureId { preview = nil }
  }
}

/// Zero-copy preview: Flutter's Metal renderer samples the CVPixelBuffer (IOSurface) that
/// VideoToolbox decoded into. No pixels ever touch Dart.
final class PreviewTexture: NSObject, FlutterTexture {
  private let lock = NSLock()
  private var latest: CVPixelBuffer?
  private weak var registry: FlutterTextureRegistry?
  private(set) var textureId: Int64 = 0

  init(registry: FlutterTextureRegistry) {
    self.registry = registry
    super.init()
    textureId = registry.register(self)
  }

  func push(_ buffer: CVPixelBuffer) {
    lock.lock(); latest = buffer; lock.unlock()  // retains this one buffer, releases the previous
    registry?.textureFrameAvailable(textureId)   // thread-safe; Flutter pulls on raster thread
  }

  func copyPixelBuffer() -> Unmanaged<CVPixelBuffer>? {
    lock.lock(); defer { lock.unlock() }
    guard let b = latest else { return nil }
    return Unmanaged.passRetained(b)
  }
}
