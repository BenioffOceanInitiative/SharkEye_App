// Per-track frame history for the review clip + shark_frames/ training export.
//
// Port of tracking.AsyncFrameEncoder + the per-track `track['frames']` deque: every frame on
// which a track was updated is downscaled to <=1080p and JPEG-encoded on a background thread,
// and written straight to a spill folder (deque maxlen 100 per track). Nothing but a few numbers
// per frame stays in RAM, however many tracks a noisy video creates: at up to 400 KB per JPEG, 30
// tracks would otherwise hold over 1 GB. See docs/MEMORY_PROFILE.md.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "sharkeye/types.h"

namespace sharkeye {

struct ClipFrame {
  std::string path;           // <=1080p JPEG in the spill folder
  int width = 0, height = 0;  // JPEG dims
  float cx = 0, cy = 0, w = 0, h = 0;  // box in SOURCE pixels
  float conf = 0;
  double length_ft = 0;
  double t_ms = 0;
};

struct ClipHistory {
  int source_width = 0, source_height = 0;
  int next_file = 0;
  std::deque<ClipFrame> frames;  // maxlen 100
};

class AsyncClipEncoder {
 public:
  static constexpr size_t kMaxFramesPerTrack = 100;
  static constexpr int kMaxW = 1920, kMaxH = 1080;

  // Each queued job pins a decoder buffer (64 MB at 5.3K). Encoding is faster than detection, so
  // two is enough to never stall the inference thread.
  explicit AsyncClipEncoder(std::string spill_dir, size_t queue_depth = 2, int jpeg_quality = 85);
  ~AsyncClipEncoder();

  // Blocks while the queue is full (bounded memory). Frame is held by refcount until encoded.
  void Submit(int track_id, const Frame& frame, float cx, float cy, float w, float h, float conf,
              double length_ft, double t_ms);
  // Waits for the queue to drain and stops the thread. Safe to call more than once.
  void Finish();
  // Valid after Finish().
  std::map<int, ClipHistory>& histories() { return histories_; }

 private:
  struct Job {
    int track_id;
    Frame frame;
    float cx, cy, w, h, conf;
    double length_ft, t_ms;
  };
  void Loop();

  const std::string spill_dir_;
  const size_t depth_;
  const int quality_;
  std::mutex mu_;
  std::condition_variable cv_push_, cv_pop_;
  std::deque<Job> queue_;
  bool stop_ = false;
  std::map<int, ClipHistory> histories_;
  std::thread thread_;  // last: started only after everything above exists
};

// Encode a strided BGRA frame as a <=max_w x max_h JPEG. Returns dims via out params.
std::vector<uint8_t> EncodeJpegFit(const Frame& f, int max_w, int max_h, int quality, int* out_w,
                                   int* out_h);

}  // namespace sharkeye
