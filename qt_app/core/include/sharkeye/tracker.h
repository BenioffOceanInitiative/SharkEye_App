// port of src/tracking.py::CustomTracker (association logic only; output writing
// lives in pipeline.cpp). Constants are copied verbatim so parity tests can diff CSVs.
#pragma once

#include <deque>
#include <map>
#include <vector>

#include "sharkeye/types.h"

namespace sharkeye {

struct Box { float cx, cy, w, h; };

struct Track {
  int id = 0;
  // Python keeps deque(maxlen=100) for these; len()/mean() are over the last 100 samples.
  std::deque<Box> positions;
  std::deque<float> confidences;
  std::deque<double> timestamps_ms;
  std::deque<double> lengths_ft;

  // The tracker keeps no pixels. Python holds a raw best frame per track; here that would pin
  // 64 MB of decoder memory per track at 5.3K, so Pipeline::Run re-decodes this index instead.
  int64_t best_frame_index = -1;
  float best_conf = 0;
  double best_ts_ms = 0;
  double best_length_ft = 0;
  Box best_pos{};

  float longest_conf = 0;
  double longest_ts_ms = 0;
  double longest_length_ft = 0;  // overwritten with the SAM length for significant tracks

  double vx = 0, vy = 0;  // pixels per ms
  int frames_since_last_detection = 0;
};

struct TrackerConfig {
  double distance_threshold = 250;
  int min_frames = 5;
  double confidence_threshold = 0.40;
  double fov_radians = 1.274090354;
  double drone_altitude_m = 40;
};

class Tracker {
 public:
  static constexpr double kReassociationGraceMs = 6000;
  static constexpr double kUnmatchableCost = 1e9;
  static constexpr double kGateGrowthPxPerS = 60;
  static constexpr double kColdStartMaxSpeedMps = 3.0;
  static constexpr double kVelocityEmaAlpha = 0.5;

  explicit Tracker(TrackerConfig cfg) : cfg_(cfg) {}

  // Same contract as CustomTracker.update(): only called on frames with >= 1 detection.
  void Update(const std::vector<Detection>& dets, const Frame& frame, double timestamp_ms);

  bool IsSignificant(const Track& t) const;
  int UniqueSharks() const { return unique_sharks_; }
  // Track ids that received a detection in the most recent Update() call (created or matched).
  const std::vector<int>& last_updated_ids() const { return last_updated_; }
  std::map<int, Track>& tracks() { return tracks_; }

  double PixelSizeM(int frame_w, int frame_h) const;
  double BBoxLengthFt(const Box& b, int frame_w, int frame_h) const;

 private:
  void CreateTrack(const Detection& d, const Frame& f, double ts);
  void UpdateTrack(Track& t, const Detection& d, const Frame& f, double ts);
  double MatchThreshold(double elapsed_ms, bool has_velocity, int fw, int fh) const;
  double Cost(const Track& t, const Detection& d, double ts) const;

  TrackerConfig cfg_;
  std::map<int, Track> tracks_;  // ordered, like Python's insertion-ordered dict (ids increase)
  int next_id_ = 1;
  int unique_sharks_ = 0;
  std::vector<int> last_updated_;
};

// Rectangular linear assignment (scipy.optimize.linear_sum_assignment equivalent).
// Returns (row, col) pairs; min(rows, cols) pairs are produced.
std::vector<std::pair<int, int>> LinearSumAssignment(const std::vector<std::vector<double>>& cost);

}  // namespace sharkeye
