// Port of keyframe_sampling.py::_keyframe_gen (scan/dense modes).
#include "sharkeye/keyframe_sampler.h"

#include <algorithm>
#include <cmath>

namespace sharkeye {

KeyframeSampler::KeyframeSampler(FrameSource& source, int dense_stride, double dense_hold_seconds)
    : src_(source), dense_stride_(dense_stride) {
  const double fps = src_.Info().fps;
  // Same conversion + floor of 3 as the Python version.
  dense_empty_limit_ =
      std::max(3, static_cast<int>(std::lround(dense_hold_seconds * fps / dense_stride_)));
  EnterScan(0);
  stats_.mode_switches = 0;  // the initial scan isn't a switch
}

void KeyframeSampler::EnterScan(int64_t from_index) {
  mode_ = Mode::kScan;
  src_.SetKeyframesOnly(true);
  src_.SeekToKeyframeAtOrBefore(from_index);
  want_ = from_index;  // skip keyframes already covered by the dense window
  ++stats_.seeks;
  ++stats_.mode_switches;
}

void KeyframeSampler::EnterDense(int64_t from_index) {
  mode_ = Mode::kDense;
  empties_ = 0;
  src_.SetKeyframesOnly(false);
  src_.SeekToKeyframeAtOrBefore(from_index);
  want_ = from_index;
  ++stats_.seeks;
  ++stats_.mode_switches;
}

bool KeyframeSampler::Next(bool prev_had_detection, Frame* out) {
  // Apply the feedback for the frame we handed out last time.
  if (has_last_) {
    if (mode_ == Mode::kScan) {
      if (prev_had_detection) EnterDense(last_idx_);  // go dense from the triggering keyframe
    } else {
      empties_ = prev_had_detection ? 0 : empties_ + 1;
      if (empties_ >= dense_empty_limit_) {
        EnterScan(last_idx_ + 1);
      } else {
        want_ = last_idx_ + dense_stride_;
      }
    }
  }

  Frame f;
  while (src_.Next(&f)) {
    if (f.index < want_) continue;  // decoded from the keyframe before the target; drop
    last_idx_ = f.index;
    has_last_ = true;
    ++stats_.sampled_frames;
    *out = std::move(f);
    return true;
  }
  // End of stream. (In Python, dense EOS falls back to scan, which immediately hits EOS too.)
  return false;
}

}  // namespace sharkeye
