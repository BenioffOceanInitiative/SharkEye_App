// Port of CustomTracker.update / _calculate_cost / _match_threshold /
// _predict_new_position / _update_track from src/tracking.py.
#include "sharkeye/tracker.h"

#include <cmath>
#include <limits>
#include <numeric>
#include <set>

namespace sharkeye {
namespace {

constexpr size_t kMaxLen = 100;  // deque(maxlen=100)
constexpr double kFeetPerMeter = 3.28084;

template <typename T>
void PushCapped(std::deque<T>& dq, T v) {
  dq.push_back(v);
  if (dq.size() > kMaxLen) dq.pop_front();
}

}  // namespace

double Tracker::PixelSizeM(int fw, int fh) const {
  const double ar = static_cast<double>(fw) / fh;
  const double long_side =
      (2 * ar * cfg_.drone_altitude_m * std::tan(cfg_.fov_radians / 2)) / std::sqrt(1 + ar * ar);
  return long_side / fw;
}

double Tracker::BBoxLengthFt(const Box& b, int fw, int fh) const {
  return std::hypot(b.w, b.h) * PixelSizeM(fw, fh) * kFeetPerMeter;  // diagonal, as in Python
}

bool Tracker::IsSignificant(const Track& t) const {
  if (static_cast<int>(t.positions.size()) < cfg_.min_frames) return false;
  const double mean =
      std::accumulate(t.confidences.begin(), t.confidences.end(), 0.0) / t.confidences.size();
  return mean > cfg_.confidence_threshold;
}

double Tracker::MatchThreshold(double elapsed_ms, bool has_velocity, int fw, int fh) const {
  double growth = kGateGrowthPxPerS;
  if (!has_velocity) {
    const double px_per_m = 1.0 / PixelSizeM(fw, fh);
    growth = std::max(kGateGrowthPxPerS, kColdStartMaxSpeedMps * px_per_m);
  }
  return cfg_.distance_threshold + growth * (elapsed_ms / 1000.0);
}

double Tracker::Cost(const Track& t, const Detection& d, double ts) const {
  const double elapsed = ts - t.timestamps_ms.back();
  if (elapsed > kReassociationGraceMs) return kUnmatchableCost;
  const Box& last = t.positions.back();
  const double px = last.cx + t.vx * elapsed;  // velocity-extrapolated prediction
  const double py = last.cy + t.vy * elapsed;
  return std::hypot(px - d.cx, py - d.cy);
}

void Tracker::CreateTrack(const Detection& d, const Frame& f, double ts) {
  Track t;
  t.id = next_id_++;
  const Box b{d.cx, d.cy, d.w, d.h};
  const double len = BBoxLengthFt(b, f.width, f.height);
  PushCapped(t.positions, b);
  PushCapped(t.confidences, d.conf);
  PushCapped(t.timestamps_ms, ts);
  PushCapped(t.lengths_ft, len);
  t.best_frame_index = f.index;
  t.best_conf = d.conf;
  t.best_ts_ms = ts;
  t.best_length_ft = len;
  t.best_pos = b;
  t.longest_conf = d.conf;
  t.longest_ts_ms = ts;
  t.longest_length_ft = len;
  tracks_.emplace(t.id, std::move(t));
}

void Tracker::UpdateTrack(Track& t, const Detection& d, const Frame& f, double ts) {
  const Box b{d.cx, d.cy, d.w, d.h};
  const double len = BBoxLengthFt(b, f.width, f.height);
  const Box prev = t.positions.back();
  const double prev_ts = t.timestamps_ms.back();

  PushCapped(t.positions, b);
  PushCapped(t.confidences, d.conf);
  PushCapped(t.timestamps_ms, ts);
  PushCapped(t.lengths_ft, len);

  if (d.conf > t.best_conf) {
    t.best_conf = d.conf;
    t.best_frame_index = f.index;
    t.best_ts_ms = ts;
    t.best_length_ft = len;
    t.best_pos = b;
  }
  if (d.conf > 0.8f && len > t.longest_length_ft) {
    t.longest_conf = d.conf;
    t.longest_ts_ms = ts;
    t.longest_length_ft = len;
  }

  const double dt = ts - prev_ts;
  if (dt > 0) {
    const double ivx = (b.cx - prev.cx) / dt;
    const double ivy = (b.cy - prev.cy) / dt;
    if (t.vx == 0 && t.vy == 0) {  // first usable velocity seeds directly
      t.vx = ivx;
      t.vy = ivy;
    } else {
      t.vx = kVelocityEmaAlpha * ivx + (1 - kVelocityEmaAlpha) * t.vx;
      t.vy = kVelocityEmaAlpha * ivy + (1 - kVelocityEmaAlpha) * t.vy;
    }
  }
}

void Tracker::Update(const std::vector<Detection>& dets, const Frame& frame, double ts) {
  std::set<int> active;

  if (tracks_.empty()) {
    for (const auto& d : dets) {
      CreateTrack(d, frame, ts);
      active.insert(next_id_ - 1);
    }
    unique_sharks_ = 1;  // mirrors Python (which sets 1 here before recounting below)
  } else {
    std::vector<int> ids;
    std::vector<std::vector<double>> cost;
    for (auto& [id, t] : tracks_) {
      ids.push_back(id);
      auto& row = cost.emplace_back();
      for (const auto& d : dets) row.push_back(Cost(t, d, ts));
    }

    std::set<int> assigned_dets;
    for (auto [ti, di] : LinearSumAssignment(cost)) {
      Track& t = tracks_.at(ids[ti]);
      assigned_dets.insert(di);
      const double elapsed = ts - t.timestamps_ms.back();
      const bool has_velocity = (t.vx != 0 || t.vy != 0);
      if (cost[ti][di] < MatchThreshold(elapsed, has_velocity, frame.width, frame.height)) {
        UpdateTrack(t, dets[di], frame, ts);
        active.insert(t.id);
      } else {
        CreateTrack(dets[di], frame, ts);
        active.insert(next_id_ - 1);
      }
    }
    for (int i = 0; i < static_cast<int>(dets.size()); ++i) {
      if (!assigned_dets.count(i)) {
        CreateTrack(dets[i], frame, ts);
        active.insert(next_id_ - 1);
      }
    }
  }

  int significant = 0;
  for (auto& [id, t] : tracks_) {
    if (IsSignificant(t)) ++significant;
    t.frames_since_last_detection = active.count(id) ? 0 : t.frames_since_last_detection + 1;
  }
  if (significant > unique_sharks_) unique_sharks_ = significant;
  last_updated_.assign(active.begin(), active.end());
}

// Kuhn–Munkres with potentials, O(n^2 m). Requires rows <= cols, so transpose if needed.
std::vector<std::pair<int, int>> LinearSumAssignment(const std::vector<std::vector<double>>& a_in) {
  const int R = static_cast<int>(a_in.size());
  const int C = R ? static_cast<int>(a_in[0].size()) : 0;
  if (R == 0 || C == 0) return {};
  const bool transposed = R > C;
  const int n = transposed ? C : R, m = transposed ? R : C;
  auto a = [&](int i, int j) { return transposed ? a_in[j][i] : a_in[i][j]; };

  const double INF = std::numeric_limits<double>::infinity();
  std::vector<double> u(n + 1), v(m + 1);
  std::vector<int> p(m + 1), way(m + 1);
  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(m + 1, INF);
    std::vector<char> used(m + 1, false);
    do {
      used[j0] = true;
      const int i0 = p[j0];
      double delta = INF;
      int j1 = 0;
      for (int j = 1; j <= m; ++j) {
        if (used[j]) continue;
        const double cur = a(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (int j = 0; j <= m; ++j) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
        else { minv[j] -= delta; }
      }
      j0 = j1;
    } while (p[j0] != 0);
    do { const int j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }

  std::vector<std::pair<int, int>> out;
  for (int j = 1; j <= m; ++j) {
    if (p[j] == 0) continue;
    const int r = p[j] - 1, c = j - 1;
    out.emplace_back(transposed ? c : r, transposed ? r : c);
  }
  return out;
}

}  // namespace sharkeye
