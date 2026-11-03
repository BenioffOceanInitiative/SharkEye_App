// The only Apple file that touches the C++ core types.
#import "SKEngine.h"

#import <AVFoundation/AVFoundation.h>
#import <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <mutex>

#include <cstdio>
#include <fstream>

#include "sharkeye/clip_history.h"
#include "sharkeye/frame_source_factory.h"
#include "sharkeye/models.h"
#include "sharkeye/pipeline.h"

@implementation SKRunConfig
@end
@implementation SKTrackResult
@end
@implementation SKRunResult
@end
@implementation SKVideoProbe
@end

namespace {

// Scales preview frames into small buffers of their own. The screen shows the preview at well
// under 1K, and handing Flutter the decoder's buffer would keep a full-resolution frame (64 MB at
// 5.3K) alive for as long as it's on screen, including under SAM's peak.
class PreviewScaler {
 public:
  ~PreviewScaler() {
    if (session_) {
      VTPixelTransferSessionInvalidate(session_);
      CFRelease(session_);
    }
    if (pool_) CFRelease(pool_);
  }

  // Returns a +1 buffer, or nullptr if the frame couldn't be scaled (the preview just skips it).
  CVPixelBufferRef Scale(CVPixelBufferRef source) {
    const size_t w = CVPixelBufferGetWidth(source), h = CVPixelBufferGetHeight(source);
    if (!session_ && VTPixelTransferSessionCreate(kCFAllocatorDefault, &session_) != noErr) return nullptr;
    if (!pool_) {
      const double s = std::min(1.0, static_cast<double>(kMaxLongSide) / std::max(w, h));
      NSDictionary* attrs = @{
        (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
        (id)kCVPixelBufferWidthKey : @(std::max<size_t>(2, static_cast<size_t>(w * s) & ~size_t{1})),
        (id)kCVPixelBufferHeightKey : @(std::max<size_t>(2, static_cast<size_t>(h * s) & ~size_t{1})),
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey : @YES,
      };
      if (CVPixelBufferPoolCreate(kCFAllocatorDefault, nullptr, (__bridge CFDictionaryRef)attrs, &pool_) != kCVReturnSuccess) {
        return nullptr;
      }
    }
    CVPixelBufferRef scaled = nullptr;
    if (CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool_, &scaled) != kCVReturnSuccess) return nullptr;
    if (VTPixelTransferSessionTransferImage(session_, source, scaled) != noErr) {
      CVPixelBufferRelease(scaled);
      return nullptr;
    }
    return scaled;
  }

 private:
  static constexpr size_t kMaxLongSide = 960;
  VTPixelTransferSessionRef session_ = nullptr;
  CVPixelBufferPoolRef pool_ = nullptr;
};

}  // namespace

static NSError* SKError(const std::exception& e) {
  return [NSError errorWithDomain:@"SharkEye"
                             code:1
                         userInfo:@{NSLocalizedDescriptionKey : @(e.what())}];
}

@implementation SKEngine {
  std::unique_ptr<sharkeye::YoloDetector> _detector;
  std::unique_ptr<sharkeye::SamSegmenter> _segmenter;
  std::shared_ptr<sharkeye::Pipeline> _pipeline;  // alive while a video runs
  std::mutex _mu;
}

- (BOOL)loadDetector:(NSString*)detector
          samEncoder:(NSString*)encoder
          samDecoder:(NSString*)decoder
               error:(NSError**)error {
  using Clock = std::chrono::steady_clock;
  auto ms_since = [](Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
  };
  try {
    auto t0 = Clock::now();
    _detector = std::make_unique<sharkeye::YoloDetector>(detector.UTF8String);
    const double load_ms = ms_since(t0);
    t0 = Clock::now();
    _detector->WarmUp();  // first CoreML run compiles the model; pay it here, not on video 1
    const double warm_ms = ms_since(t0);
    t0 = Clock::now();
    _segmenter = std::make_unique<sharkeye::SamSegmenter>(encoder.UTF8String, decoder.UTF8String);
    const double sam_ms = ms_since(t0);
#if TARGET_OS_SIMULATOR
    NSString* backend = @"YOLO: ORT CPU (Simulator has no Neural Engine)";
#else
    NSString* backend = @"YOLO: ORT CoreML EP (Neural Engine/GPU)";
#endif
    if (self.log) {
      self.log([NSString stringWithFormat:@"[models] YOLO load %.0f ms + warm-up %.0f ms, SAM load %.0f ms | %@ | SAM: ORT CPU",
                                          load_ms, warm_ms, sam_ms, backend]);
    }
    return YES;
  } catch (const std::exception& e) {
    if (error) *error = SKError(e);
    return NO;
  }
}

+ (SKVideoProbe*)probe:(NSString*)path {
  SKVideoProbe* p = [SKVideoProbe new];
  p.path = path;
  p.ok = NO;
  try {
    auto src = sharkeye::OpenFrameSource(path.UTF8String);
    const auto info = src->Info();
    p.width = info.width;
    p.height = info.height;
    p.fps = info.fps;
    p.frames = static_cast<NSInteger>(info.total_frames);
    p.ok = info.width > 0 && info.height > 0;
    if (!p.ok) p.error = @"Could not read the video dimensions";
  } catch (const std::exception& e) {
    p.error = @(e.what());
  }
  return p;
}

- (SKRunResult*)run:(SKRunConfig*)c
           progress:(SKProgressBlock)progress
            preview:(SKPreviewBlock)preview
         detections:(SKPreviewDetectionsBlock)detections
              error:(NSError**)error {
  if (!_detector || !_segmenter) {
    if (error)
      *error = [NSError errorWithDomain:@"SharkEye"
                                   code:2
                               userInfo:@{NSLocalizedDescriptionKey : @"Models are not loaded"}];
    return nil;
  }
  std::shared_ptr<sharkeye::Pipeline> pipeline;
  {
    std::lock_guard<std::mutex> lk(_mu);
    _pipeline = std::make_shared<sharkeye::Pipeline>(*_detector, *_segmenter);
    pipeline = _pipeline;
  }
  try {
    auto source = sharkeye::OpenFrameSource(c.videoPath.UTF8String);
    sharkeye::RunRequest req;
    req.video_path = c.videoPath.UTF8String;
    req.output_dir = c.outputDir.UTF8String;
    req.drone_name = c.droneName.UTF8String;
    req.flight_location = c.flightLocation.UTF8String;
    req.altitude_m = c.altitudeM;
    req.fov_radians = c.fovRadians;
    req.confidence_threshold = c.confidenceThreshold;
    req.min_frames = static_cast<int>(c.minFrames);
    req.export_shark_frames = c.exportSharkFrames;

    sharkeye::Callbacks cb;
    cb.on_progress = [progress](int64_t s, int64_t cur, int64_t tot, int sharks, const char* st) {
      progress(s, cur, tot, sharks, @(st));
    };
    auto scaler = std::make_shared<PreviewScaler>();
    cb.on_preview = [preview, scaler](const sharkeye::Frame& f) {
      if (!f.native_handle) return;
      CVPixelBufferRef scaled = scaler->Scale(static_cast<CVPixelBufferRef>(f.native_handle));
      if (!scaled) return;
      preview(scaled);
      CVPixelBufferRelease(scaled);
    };
    cb.on_preview_detections = [detections](const sharkeye::Frame& f,
                                            const std::vector<sharkeye::Detection>& dets) {
      NSMutableArray<NSNumber*>* boxes = [NSMutableArray arrayWithCapacity:dets.size() * 5];
      for (const auto& d : dets) {
        [boxes addObject:@(d.cx)];
        [boxes addObject:@(d.cy)];
        [boxes addObject:@(d.w)];
        [boxes addObject:@(d.h)];
        [boxes addObject:@(d.conf)];
      }
      detections(f.width, f.height, boxes);
    };
    SKLogBlock log = self.log;
    cb.on_log = [log](const std::string& line) {
      if (log) log(@(line.c_str()));
    };

    sharkeye::RunResult r = pipeline->Run(*source, req, cb);
    {
      std::lock_guard<std::mutex> lk(_mu);
      _pipeline.reset();
    }

    SKRunResult* out = [SKRunResult new];
    out.csvPath = @(r.csv_path.c_str());
    NSMutableArray* tracks = [NSMutableArray array];
    for (const auto& t : r.tracks) {
      SKTrackResult* tr = [SKTrackResult new];
      tr.trackId = t.track_id;
      tr.lengthFt = t.length_ft;
      tr.bestConfidence = t.best_conf;
      tr.averageConfidence = t.avg_conf;
      tr.detections = t.detections;
      tr.bestTimestampMs = static_cast<NSInteger>(t.best_ts_ms);
      tr.significant = t.significant;
      tr.framePath = @(t.frame_path.c_str());
      tr.boundingBoxPath = @(t.bbox_path.c_str());
      tr.maskPath = t.mask_path.empty() ? nil : @(t.mask_path.c_str());
      tr.clipDir = t.clip_dir.empty() ? nil : @(t.clip_dir.c_str());
      [tracks addObject:tr];
    }
    out.tracks = tracks;
    NSMutableDictionary* timings = [NSMutableDictionary dictionary];
    for (const auto& [k, v] : r.timings_ms) timings[@(k.c_str())] = @(v);
    out.timingsMs = timings;
    return out;
  } catch (const std::exception& e) {
    {
      std::lock_guard<std::mutex> lk(_mu);
      _pipeline.reset();
    }
    if (error) *error = SKError(e);
    return nil;
  }
}

// Review-clip extraction for legacy tracking_gifs/*.mp4 (written by OpenCV as mp4v, which
// VideoToolbox does not decode). AVAssetReader with decoded BGRA output uses AVFoundation's
// full codec set; this is a one-off per clip, so the hardware passthrough path isn't needed.
static NSInteger WriteJpeg(const sharkeye::Frame& f, NSString* outDir, NSInteger n, NSInteger maxW, NSInteger maxH) {
  int w = 0, h = 0;
  const auto jpeg = sharkeye::EncodeJpegFit(f, static_cast<int>(maxW), static_cast<int>(maxH), 85, &w, &h);
  char name[32];
  std::snprintf(name, sizeof name, "/frame_%04ld.jpg", static_cast<long>(n));
  std::ofstream(std::string(outDir.UTF8String) + name, std::ios::binary)
      .write(reinterpret_cast<const char*>(jpeg.data()), static_cast<std::streamsize>(jpeg.size()));
  return n + 1;
}

+ (NSInteger)extractClipFrames:(NSString*)path
                        outDir:(NSString*)outDir
                      maxWidth:(NSInteger)maxW
                     maxHeight:(NSInteger)maxH
                         error:(NSError**)error {
  [[NSFileManager defaultManager] createDirectoryAtPath:outDir
                            withIntermediateDirectories:YES
                                             attributes:nil
                                                  error:nil];
  NSInteger n = 0;
  @autoreleasepool {
    AVURLAsset* asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:path] options:nil];
    AVAssetTrack* track = [[asset tracksWithMediaType:AVMediaTypeVideo] firstObject];
    NSError* readerError = nil;
    AVAssetReader* reader = track ? [AVAssetReader assetReaderWithAsset:asset error:&readerError] : nil;
    if (reader) {
      AVAssetReaderTrackOutput* out = [AVAssetReaderTrackOutput
          assetReaderTrackOutputWithTrack:track
                           outputSettings:@{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)}];
      out.alwaysCopiesSampleData = NO;
      if ([reader canAddOutput:out]) [reader addOutput:out];
      if ([reader startReading]) {
        while (CMSampleBufferRef sample = [out copyNextSampleBuffer]) {
          CVPixelBufferRef pb = CMSampleBufferGetImageBuffer(sample);
          if (pb) {
            CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
            sharkeye::Frame f;
            f.width = static_cast<int>(CVPixelBufferGetWidth(pb));
            f.height = static_cast<int>(CVPixelBufferGetHeight(pb));
            f.stride = static_cast<int>(CVPixelBufferGetBytesPerRow(pb));
            f.bgra = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(pb));
            if (f.bgra) n = WriteJpeg(f, outDir, n, maxW, maxH);
            CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
          }
          CFRelease(sample);
        }
        if (reader.status == AVAssetReaderStatusCompleted && n > 0) return n;
      }
    }
  }
  // Fallback: the platform FrameSource (VideoToolbox; handles H.264/HEVC clips).
  try {
    auto src = sharkeye::OpenFrameSource(path.UTF8String);
    src->SetKeyframesOnly(false);
    src->SeekToKeyframeAtOrBefore(0);
    sharkeye::Frame f;
    n = 0;
    while (src->Next(&f)) {
      n = WriteJpeg(f, outDir, n, maxW, maxH);
      f = sharkeye::Frame{};
    }
    return n;
  } catch (const std::exception& e) {
    if (error) *error = SKError(e);
    return -1;
  }
}

- (void)cancel {
  std::lock_guard<std::mutex> lk(_mu);
  if (_pipeline) _pipeline->Cancel();
}

@end
