// Shared C++ core: compiled unchanged into the iOS/macOS framework
// and the Windows DLL. Everything in src/ is ONE implementation for all three platforms.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sharkeye {

// A decoded frame: 8-bit BGRA, row-major, `stride` bytes per row.
//
// `owner` keeps the platform buffer alive (a locked CVPixelBuffer on Apple, a mapped
// staging texture / heap buffer on Windows). Copying a Frame is a refcount bump, not a
// pixel copy, but holding one pins 16 MB (2.7K) to 64 MB (5.3K) of decoder memory. Never store
// a Frame per track: record its index and re-decode it (see Pipeline::Run).
struct Frame {
  int width = 0;
  int height = 0;
  int stride = 0;
  const uint8_t* bgra = nullptr;
  int64_t index = -1;            // frame number in the source video
  std::shared_ptr<void> owner;
  // Platform handle for zero-copy preview (CVPixelBufferRef on Apple; null on Windows).
  void* native_handle = nullptr;

  bool valid() const { return bgra != nullptr; }
};

// Center-x, center-y, width, height in SOURCE pixels (same convention as the Python tracker).
struct Detection {
  float cx, cy, w, h, conf;
};

struct VideoInfo {
  int width = 0;
  int height = 0;
  double fps = 30.0;
  int64_t total_frames = 0;
};

// The ONLY per-platform piece of the inference pipeline. Mirrors what PyAV gives
// keyframe_sampling.py: seek to a keyframe, toggle keyframe-only decode, pull frames.
//   - darwin/Classes/AVFrameSource.mm   (AVAssetReader passthrough + VideoToolbox)
//   - windows/mf_frame_source.cpp       (Media Foundation + D3D11 hardware decode)
class FrameSource {
 public:
  virtual ~FrameSource() = default;
  virtual VideoInfo Info() const = 0;
  // After this, the next Next() returns the keyframe at/before `frame_index`.
  virtual bool SeekToKeyframeAtOrBefore(int64_t frame_index) = 0;
  // true  = decode sync samples only (PyAV skip_frame='NONKEY'), used while scanning water.
  // false = decode every frame, used in the dense window around a detection.
  virtual void SetKeyframesOnly(bool keyframes_only) = 0;
  // Decode the next frame in the current mode. Returns false at end of stream.
  virtual bool Next(Frame* out) = 0;
  // Decode one frame by index, holding as little as possible. Returns the frame at that index, or
  // the nearest one the decoder produced, so check out->index. False if it produced nothing.
  virtual bool DecodeExact(int64_t index, Frame* out) {
    SetKeyframesOnly(false);
    if (!SeekToKeyframeAtOrBefore(index)) return false;
    Frame f;
    bool got = false;
    while (Next(&f)) {
      got = true;
      if (f.index >= index) break;
    }
    if (got) *out = std::move(f);
    return got;
  }
  // Optional: free the decoder's buffer pool before a memory-heavy stage. Frames already handed
  // out stay valid. The next SeekToKeyframeAtOrBefore() brings the decoder back.
  virtual void ReleaseDecoder() {}
};

}  // namespace sharkeye
