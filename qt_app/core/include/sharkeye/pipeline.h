// the per-video processing loop (VideoProcessingWorker.run + CustomTracker
// .save_best_frames + the CSV writer), shared by every platform. Platform wrappers create
// a FrameSource, call Run() on a background thread, and forward the callbacks to Dart.
#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "sharkeye/models.h"
#include "sharkeye/types.h"

namespace sharkeye {

struct RunRequest {
  std::string video_path;
  std::string output_dir;
  std::string drone_name;
  std::string flight_location;
  double altitude_m = 40;
  double fov_radians = 1.274090354;
  double confidence_threshold = 0.40;
  int min_frames = 5;
  // Write shark_frames/<video>_<id>/ (per-frame JPEGs + YOLO labels + meta.json). This is
  // the review clip AND the retraining export; off saves disk on iPad.
  bool export_shark_frames = true;
};

struct TrackResult {
  int track_id;
  double length_ft;
  float best_conf;
  double avg_conf;
  int detections;
  double best_ts_ms;
  bool significant;
  std::string frame_path, bbox_path, mask_path;  // mask_path empty for sub-threshold tracks
  std::string clip_dir;                           // shark_frames/<video>_<id>, if exported
};

struct RunResult {
  std::string csv_path;
  std::vector<TrackResult> tracks;
  std::map<std::string, double> timings_ms;
};

struct Callbacks {
  // All invoked on the WORKER thread. Wrappers must hop to the platform thread before
  // touching Flutter APIs (just like Qt: never touch widgets from a worker thread).
  std::function<void(int64_t sampled, int64_t current, int64_t total, int sharks,
                     const char* status)> on_progress;   // throttled to ~4 Hz
  std::function<void(const Frame&)> on_preview;          // throttled to ~10 Hz
  // Optional: the detections on the frame just passed to on_preview (source pixels), so a
  // UI can draw the live "Shark: 0.87" boxes the PyQt6 preview shows. Same thread/rate.
  std::function<void(const Frame&, const std::vector<Detection>&)> on_preview_detections;
  std::function<void(const std::string&)> on_log;        // human-readable dev log lines
};

class Pipeline {
 public:
  Pipeline(YoloDetector& detector, SamSegmenter& segmenter)
      : detector_(detector), segmenter_(segmenter) {}

  RunResult Run(FrameSource& source, const RunRequest& req, const Callbacks& cb);
  void Cancel() { cancelled_ = true; }

 private:
  YoloDetector& detector_;
  SamSegmenter& segmenter_;
  std::atomic<bool> cancelled_{false};
};

}  // namespace sharkeye
