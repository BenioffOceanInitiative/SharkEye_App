// port of src/keyframe_sampling.py::_keyframe_gen.
//
// Python uses a generator with a send(had_detection) feedback contract. C++ has no
// generators, so this is the same state machine turned into a pull API:
//   Frame f; bool had = false;
//   while (sampler.Next(had, &f)) { had = !detector.Detect(f).empty(); ... }
#pragma once

#include "sharkeye/types.h"

namespace sharkeye {

struct SamplingStats {
  int64_t sampled_frames = 0;
  int64_t seeks = 0;
  int64_t mode_switches = 0;
};

class KeyframeSampler {
 public:
  static constexpr int kDefaultDenseStride = 5;

  // See _DENSE_HOLD_SECONDS in keyframe_sampling.py for how dense_hold_seconds interacts
  // with the tracker's re-association grace.
  KeyframeSampler(FrameSource& source, int dense_stride = kDefaultDenseStride, double dense_hold_seconds = 2.5);

  // `prev_had_detection` is the detector result for the frame returned by the PREVIOUS
  // call (ignored on the first call) — the equivalent of generator.send(had_detection).
  bool Next(bool prev_had_detection, Frame* out);

  bool in_dense_mode() const { return mode_ == Mode::kDense; }
  const SamplingStats& stats() const { return stats_; }

 private:
  enum class Mode { kScan, kDense };
  void EnterScan(int64_t from_index);
  void EnterDense(int64_t from_index);

  FrameSource& src_;
  const int dense_stride_;
  int dense_empty_limit_;
  Mode mode_ = Mode::kScan;
  int64_t want_ = 0;        // next frame index we accept (earlier decoded frames are dropped)
  int64_t last_idx_ = -1;
  bool has_last_ = false;
  int empties_ = 0;
  SamplingStats stats_;
};

}  // namespace sharkeye
