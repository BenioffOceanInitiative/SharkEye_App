// Decode-ahead wrapper: overlaps video decode with YOLO inference.
//
// The KeyframeSampler only ever (a) reads frames sequentially, or (b) seeks when it switches
// between scan and dense mode. So a background thread can keep decoding forward in the
// current mode while the detector runs; a seek or mode change just discards whatever was
// decoded ahead and restarts there. The sampler's frame selection is unchanged — it still
// filters by its own `want_` index — this only moves decode off the critical path.
//
// Memory: at most `depth` emitted frames are held (1 by default; 64 MB at 5.3K BGRA). One is
// enough because decoding is several times faster than detection.
// In dense mode frames the sampler would skip (between strides) are released immediately
// on the decode thread instead of being queued.
#pragma once

#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

#include "sharkeye/types.h"

namespace sharkeye {

class PrefetchingFrameSource final : public FrameSource {
 public:
  PrefetchingFrameSource(FrameSource& inner, int dense_stride, size_t depth = 1);
  ~PrefetchingFrameSource() override;

  VideoInfo Info() const override { return info_; }
  bool SeekToKeyframeAtOrBefore(int64_t frame_index) override;
  void SetKeyframesOnly(bool keyframes_only) override;
  bool Next(Frame* out) override;

 private:
  void Start();
  void Stop();  // joins the decode thread and drops anything decoded ahead
  void DecodeLoop();

  FrameSource& inner_;
  const VideoInfo info_;
  const int dense_stride_;
  const size_t depth_;

  std::thread thread_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Frame> queue_;
  bool running_ = false;
  bool stop_ = false;
  bool eos_ = false;
  bool keyframes_only_ = true;
  int64_t min_index_ = 0;  // decode thread only emits frames at/after this index
};

}  // namespace sharkeye
