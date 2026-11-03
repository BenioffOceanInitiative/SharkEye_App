// Apple implementation of sharkeye::FrameSource (iPadOS + macOS, same file).
#pragma once

#import <AVFoundation/AVFoundation.h>
#import <VideoToolbox/VideoToolbox.h>

#include <deque>
#include <string>

#include "sharkeye/types.h"

namespace sharkeye {

// AVAssetReader in *passthrough* mode hands us compressed HEVC/H.264 samples; we decide per
// sample whether to decode it, and decode with a VTDecompressionSession (hardware media
// engine). That is the Apple equivalent of PyAV skip_frame='NONKEY' + videotoolbox hwaccel:
// in scan mode non-sync samples are never decoded at all.
class AVFrameSource final : public FrameSource {
 public:
  explicit AVFrameSource(const std::string& path);
  ~AVFrameSource() override;

  VideoInfo Info() const override { return info_; }
  bool SeekToKeyframeAtOrBefore(int64_t frame_index) override;
  void SetKeyframesOnly(bool keyframes_only) override { keyframes_only_ = keyframes_only; }
  bool Next(Frame* out) override;
  bool DecodeExact(int64_t index, Frame* out) override;
  void ReleaseDecoder() override;

 private:
  bool CreateSession();
  bool StartReader(CMTime start);
  bool DecodeSample(CMSampleBufferRef sample);
  Frame MakeFrame(CVPixelBufferRef pb, CMTime pts) const;

  AVURLAsset* asset_ = nil;
  AVAssetTrack* track_ = nil;
  AVAssetReader* reader_ = nil;
  AVAssetReaderTrackOutput* output_ = nil;
  VTDecompressionSessionRef session_ = nullptr;
  CMVideoFormatDescriptionRef format_ = nullptr;
  VideoInfo info_;
  bool keyframes_only_ = true;

  // VideoToolbox emits frames in DECODE order. HEVC with B-frames needs a small reorder
  // buffer to hand frames out in presentation order (PyAV/libavcodec did this for us). Each
  // entry pins a full frame, so streams without B-frames don't buffer at all.
  struct Pending { CMTime pts; CVPixelBufferRef pb; };
  std::deque<Pending> reorder_;
  static constexpr size_t kReorderDepth = 4;
  size_t reorder_depth_ = kReorderDepth;
  bool eos_ = false;
};

}  // namespace sharkeye
