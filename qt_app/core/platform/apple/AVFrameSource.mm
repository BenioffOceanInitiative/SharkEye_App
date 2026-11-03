// Objective-C++ so it can implement the C++ FrameSource interface
// while calling AVFoundation / VideoToolbox directly. Shared by iOS and macOS.
#import "AVFrameSource.h"

#include <algorithm>
#include <cmath>

namespace sharkeye {

AVFrameSource::AVFrameSource(const std::string& path) {
  NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
  // On iPad the path comes from a security-scoped bookmark (Files picker / USB-C drive);
  // the Swift side calls startAccessingSecurityScopedResource() before constructing this.
  asset_ = [AVURLAsset URLAssetWithURL:url options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
  // (Synchronous accessors for brevity; production code uses the async load(...) APIs.)
  track_ = [[asset_ tracksWithMediaType:AVMediaTypeVideo] firstObject];
  if (!track_) throw std::runtime_error("no video track");

  const CGSize size = track_.naturalSize;
  info_.width = static_cast<int>(size.width);
  info_.height = static_cast<int>(size.height);
  info_.fps = track_.nominalFrameRate;
  info_.total_frames = static_cast<int64_t>(CMTimeGetSeconds(asset_.duration) * info_.fps);
  format_ = (__bridge_retained CMVideoFormatDescriptionRef)track_.formatDescriptions.firstObject;
  reorder_depth_ = track_.requiresFrameReordering ? kReorderDepth : 1;

  if (!CreateSession()) throw std::runtime_error("VTDecompressionSessionCreate failed");

  StartReader(kCMTimeZero);
}

bool AVFrameSource::CreateSession() {
  // Ask VideoToolbox for BGRA, IOSurface-backed + Metal-compatible:
  //  - BGRA: what the shared core expects (10-bit HEVC -> 8-bit BGRA is done on the GPU).
  //  - IOSurface/Metal: lets the Flutter preview Texture display the SAME buffer, zero-copy.
  NSDictionary* attrs = @{
    (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
    (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
    (id)kCVPixelBufferMetalCompatibilityKey : @YES,
  };
  NSDictionary* spec = @{
#if TARGET_OS_OSX
    (id)kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder : @YES,
#endif
  };
  OSStatus st = VTDecompressionSessionCreate(kCFAllocatorDefault, format_,
                                             (__bridge CFDictionaryRef)spec,
                                             (__bridge CFDictionaryRef)attrs, nullptr, &session_);
  return st == noErr;
}

void AVFrameSource::ReleaseDecoder() {
  for (auto& p : reorder_) CVPixelBufferRelease(p.pb);
  reorder_.clear();
  [reader_ cancelReading];
  reader_ = nil;
  output_ = nil;
  eos_ = true;
  if (session_) {
    VTDecompressionSessionInvalidate(session_);
    CFRelease(session_);
    session_ = nullptr;
  }
}

AVFrameSource::~AVFrameSource() {
  [reader_ cancelReading];
  for (auto& p : reorder_) CVPixelBufferRelease(p.pb);
  if (session_) {
    VTDecompressionSessionInvalidate(session_);
    CFRelease(session_);
  }
  if (format_) CFRelease(format_);
}

bool AVFrameSource::StartReader(CMTime start) {
  // AVAssetReader can't seek once started, so a seek = a new reader with a new timeRange.
  // That's fine: the sampler only seeks on scan<->dense switches (a handful per video).
  [reader_ cancelReading];
  NSError* err = nil;
  reader_ = [AVAssetReader assetReaderWithAsset:asset_ error:&err];
  if (!reader_) return false;
  // outputSettings:nil => passthrough (compressed samples, no decode). For passthrough
  // outputs the reader starts at the sync sample at/before timeRange.start, which is exactly
  // the "keyframe at/before" contract the sampler relies on.
  output_ = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track_ outputSettings:nil];
  output_.alwaysCopiesSampleData = NO;
  [reader_ addOutput:output_];
  reader_.timeRange = CMTimeRangeMake(start, kCMTimePositiveInfinity);
  eos_ = false;
  return [reader_ startReading];
}

bool AVFrameSource::SeekToKeyframeAtOrBefore(int64_t frame_index) {
  for (auto& p : reorder_) CVPixelBufferRelease(p.pb);
  reorder_.clear();
  if (!session_ && !CreateSession()) return false;  // brought back after ReleaseDecoder()
  VTDecompressionSessionWaitForAsynchronousFrames(session_);
  return StartReader(CMTimeMakeWithSeconds(frame_index / info_.fps, 600));
}

static bool IsSync(CMSampleBufferRef sample) {
  CFArrayRef atts = CMSampleBufferGetSampleAttachmentsArray(sample, false);
  if (!atts || CFArrayGetCount(atts) == 0) return true;
  auto dict = (CFDictionaryRef)CFArrayGetValueAtIndex(atts, 0);
  return !CFDictionaryContainsKey(dict, kCMSampleAttachmentKey_NotSync);
}

bool AVFrameSource::DecodeSample(CMSampleBufferRef sample) {
  __block bool ok = false;
  auto* reorder = &reorder_;
  // Flags 0 => synchronous decode: the handler runs before this call returns.
  VTDecompressionSessionDecodeFrameWithOutputHandler(
      session_, sample, 0, nullptr,
      ^(OSStatus status, VTDecodeInfoFlags, CVImageBufferRef image, CMTime pts, CMTime) {
        if (status != noErr || !image) return;
        CVPixelBufferRetain(image);
        reorder->push_back({pts, image});
        ok = true;
      });
  return ok;
}

Frame AVFrameSource::MakeFrame(CVPixelBufferRef pb, CMTime pts) const {
  CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
  Frame f;
  f.width = static_cast<int>(CVPixelBufferGetWidth(pb));
  f.height = static_cast<int>(CVPixelBufferGetHeight(pb));
  f.stride = static_cast<int>(CVPixelBufferGetBytesPerRow(pb));
  // Unified memory on Apple silicon: this is a mapping of the decoder's output, not a copy.
  f.bgra = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(pb));
  f.index = std::llround(CMTimeGetSeconds(pts) * info_.fps);
  f.native_handle = pb;
  f.owner = std::shared_ptr<void>(pb, [](void* p) {
    auto buf = static_cast<CVPixelBufferRef>(p);
    CVPixelBufferUnlockBaseAddress(buf, kCVPixelBufferLock_ReadOnly);
    CVPixelBufferRelease(buf);
  });
  return f;
}

bool AVFrameSource::DecodeExact(int64_t index, Frame* out) {
  if (!SeekToKeyframeAtOrBefore(index)) return false;
  // Decode order is fine here: every frame except the target is released as soon as it arrives,
  // so this holds one frame however the stream is reordered. The target may be the sync sample
  // that starts the next GOP, because the seek can land just before it. Only a sync sample past
  // the target means it isn't coming, and then the closest frame seen so far is returned.
  auto frame_index = [this](CMTime pts) { return std::llround(CMTimeGetSeconds(pts) * info_.fps); };
  Pending best{kCMTimeInvalid, nullptr};
  for (;;) {
    CMSampleBufferRef sample = [output_ copyNextSampleBuffer];
    if (!sample) break;
    if (best.pb && IsSync(sample) && frame_index(CMSampleBufferGetPresentationTimeStamp(sample)) > index) {
      CFRelease(sample);
      break;
    }
    DecodeSample(sample);
    CFRelease(sample);
    for (const Pending& p : reorder_) {
      const auto distance = std::llabs(frame_index(p.pts) - index);
      if (!best.pb || distance < std::llabs(frame_index(best.pts) - index)) {
        if (best.pb) CVPixelBufferRelease(best.pb);
        best = p;
      } else {
        CVPixelBufferRelease(p.pb);
      }
    }
    reorder_.clear();
    if (best.pb && frame_index(best.pts) == index) break;
  }
  if (!best.pb) return false;
  *out = MakeFrame(best.pb, best.pts);  // takes over our retain
  return true;
}

bool AVFrameSource::Next(Frame* out) {
  // Fill the reorder buffer until we can safely emit the earliest-PTS frame.
  while (!eos_ && reorder_.size() < (keyframes_only_ ? 1 : reorder_depth_)) {
    CMSampleBufferRef sample = [output_ copyNextSampleBuffer];
    if (!sample) {
      eos_ = true;
      break;
    }
    // Scan mode: skip non-keyframes WITHOUT decoding them. This is the whole speed-up.
    if (!keyframes_only_ || IsSync(sample)) DecodeSample(sample);
    CFRelease(sample);
  }
  if (reorder_.empty()) return false;

  auto it = std::min_element(reorder_.begin(), reorder_.end(), [](const Pending& a, const Pending& b) {
    return CMTimeCompare(a.pts, b.pts) < 0;
  });
  Pending p = *it;
  reorder_.erase(it);
  *out = MakeFrame(p.pb, p.pts);  // takes over our retain
  return true;
}

}  // namespace sharkeye
