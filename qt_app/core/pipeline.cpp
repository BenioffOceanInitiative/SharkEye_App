// Shared processing loop. Writes the SAME on-disk layout the Python
// app does (frames/, bounding_boxes/, masks/, detection_results/<video>.mp4.csv) so the
// review screen, history UI and cloud upload don't care which engine produced a run.
#include "sharkeye/pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>

#include "sharkeye/clip_history.h"
#include "sharkeye/image_util.h"
#include "sharkeye/keyframe_sampler.h"
#include "sharkeye/memory_info.h"
#include "sharkeye/prefetching_frame_source.h"
#include "sharkeye/tracker.h"

namespace fs = std::filesystem;

namespace sharkeye {
namespace {

using Clock = std::chrono::steady_clock;

double MsSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string MmSs(double ms) {  // CustomTracker._format_timestamp
  const int s = static_cast<int>(ms / 1000);
  char buf[8];
  std::snprintf(buf, sizeof buf, "%02d:%02d", (s / 60) % 60, s % 60);
  return buf;
}

// printf-style log line -> Callbacks::on_log (forwarded to the Flutter console by the wrappers).
void Log(const Callbacks& cb, const char* fmt, ...) {
  if (!cb.on_log) return;
  char buf[512];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buf, sizeof buf, fmt, args);
  va_end(args);
  cb.on_log(buf);
}

void LogMemory(const Callbacks& cb, const char* stage) {
  const int64_t available = AvailableMemoryBytes();
  Log(cb, "[mem] %s: footprint %lld MB, peak %lld MB, available %s", stage,
      static_cast<long long>(PhysFootprintBytes() / 1000000),
      static_cast<long long>(PeakFootprintBytes() / 1000000),
      available < 0 ? "unknown" : (std::to_string(available / 1000000) + " MB").c_str());
}

// What SAM needs beyond the current footprint, from runs on an M2 with the per-head encoder:
// about 420 MB of weights, about 250 MB of encoder activations, and about 15 bytes per source
// pixel after the decoder (float mask, byte mask, labels, two RGB copies). Rounded up, because
// the system can also run out of pages before the app reaches its own limit.
constexpr int64_t kSamWeightsBytes = 450 * 1000 * 1000;
constexpr int64_t kSamEncodeBytes = 300 * 1000 * 1000;
int64_t SamRunBytes(int width, int height) {
  return kSamEncodeBytes + static_cast<int64_t>(width) * height * 15;
}

// True when `needed` bytes fit. Only iOS reports a limit; everywhere else this always passes.
bool MemoryFits(int64_t needed) {
  const int64_t available = AvailableMemoryBytes();
  return available < 0 || available >= needed;
}

constexpr const char* kYoloClassNames[] = {"shark", "kelp", "other"};  // YOLO_CLASS_NAMES

std::string JsonString(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out + "\"";
}

std::string CsvEscape(const std::string& s) {
  if (s.find_first_of(",\"\n") == std::string::npos) return s;
  std::string out = "\"";
  for (char c : s) out += (c == '"') ? std::string("\"\"") : std::string(1, c);
  return out + "\"";
}

// CSV: identical columns to sharkeye_app.py so the review editor reads it as-is. Written to a
// temp file and renamed, so a kill during a rewrite leaves the previous complete copy.
void WriteCsv(const std::string& path, const RunRequest& req, Tracker& tracker,
              const std::vector<TrackResult>& tracks) {
  const std::string tmp = path + ".tmp";
  {
    std::ofstream csv(tmp);
    csv << "video_name,Flight Location,Drone,Altitude,Track Id,Length (ft),Highest Conf Timestamp,"
           "Longest Length Timestamp,Highest Confidence,Average Confidence,Lowest Confidence,"
           "Longest Length,Highest Confidence Length,Number of Detections,Meets Thresholds,"
           "Confidence of Longest Length,Label,manual_length_px,manual_length_ft\n";
    for (const auto& tr : tracks) {
      const Track& t = tracker.tracks().at(tr.track_id);
      const auto [lo, hi] = std::minmax_element(t.confidences.begin(), t.confidences.end());
      csv << CsvEscape(req.video_path) << ',' << CsvEscape(req.flight_location) << ','
          << CsvEscape(req.drone_name) << ',' << req.altitude_m << ',' << tr.track_id << ','
          << t.longest_length_ft << ',' << MmSs(t.best_ts_ms) << ',' << MmSs(t.longest_ts_ms) << ','
          << *hi << ',' << tr.avg_conf << ',' << *lo << ',' << t.best_length_ft << ','
          << t.longest_length_ft << ',' << tr.detections << ','
          << (tr.significant ? "True" : "False") << ',' << t.longest_conf << ",Shark,,\n";
    }
  }
  fs::rename(tmp, path);
}

}  // namespace

RunResult Pipeline::Run(FrameSource& source, const RunRequest& req, const Callbacks& cb) {
  cancelled_ = false;
  RunResult result;
  const VideoInfo info = source.Info();
  const std::string video_file = fs::path(req.video_path).filename().string();  // DJI_0032.mp4
  const auto t_total = Clock::now();
  Log(cb, "[video] %s: %dx%d @ %.2f fps, %lld frames (%.1f s)", video_file.c_str(), info.width,
      info.height, info.fps, static_cast<long long>(info.total_frames), info.total_frames / info.fps);

  if (!detector_.loaded()) {  // the previous video's segmentation freed it
    const auto t_reload = Clock::now();
    detector_.EnsureLoaded();
    Log(cb, "[models] YOLO reloaded in %.0f ms", MsSince(t_reload));
  }
  LogMemory(cb, "start");

  Tracker tracker({/*distance_threshold=*/250, req.min_frames, req.confidence_threshold,
                   req.fov_radians, req.altitude_m});
  // Decode the next frames on a background thread while YOLO runs on the current one.
  auto prefetch = std::make_unique<PrefetchingFrameSource>(source, KeyframeSampler::kDefaultDenseStride);
  auto sampler_owner = std::make_unique<KeyframeSampler>(*prefetch, KeyframeSampler::kDefaultDenseStride);
  KeyframeSampler& sampler = *sampler_owner;
  // Per-track <=1080p JPEG history, encoded off the inference thread (AsyncFrameEncoder) and kept
  // on disk until the export below moves it into shark_frames/. A cancelled run or a re-run of
  // the same video leaves nothing behind.
  const fs::path spill_dir = fs::path(req.output_dir) / ".clip_spill" / video_file;
  struct SpillCleanup {
    fs::path dir;
    ~SpillCleanup() {
      std::error_code ec;
      fs::remove_all(dir, ec);
      fs::remove(dir.parent_path(), ec);  // only succeeds once it's empty
    }
  } spill_cleanup{spill_dir};
  std::unique_ptr<AsyncClipEncoder> clips;
  if (req.export_shark_frames) clips = std::make_unique<AsyncClipEncoder>(spill_dir.string());

  double t_decode = 0, t_detect = 0, t_track = 0;
  const auto t_loop = Clock::now();
  auto last_progress = Clock::now() - std::chrono::seconds(1);
  auto last_preview = last_progress;
  auto last_log = Clock::now();
  bool was_dense = false;

  // ---- Inference loop: sampler -> YOLO -> tracker (VideoProcessingWorker.run) ----
  Frame frame;
  bool had_detection = false;
  for (;;) {
    auto t0 = Clock::now();
    if (cancelled_ || !sampler.Next(had_detection, &frame)) break;
    t_decode += MsSince(t0);  // time blocked waiting on decode (overlapped with detect)

    t0 = Clock::now();
    const auto dets = detector_.Detect(frame, static_cast<float>(req.confidence_threshold));
    t_detect += MsSince(t0);
    had_detection = !dets.empty();

    if (had_detection) {
      t0 = Clock::now();
      // Keyframe mode: timestamps come from frame_num / fps (see CLAUDE.md).
      const double ts = frame.index * 1000.0 / info.fps;
      tracker.Update(dets, frame, ts);
      if (clips) {
        for (int id : tracker.last_updated_ids()) {
          const Track& t = tracker.tracks().at(id);
          const Box& b = t.positions.back();
          clips->Submit(id, frame, b.cx, b.cy, b.w, b.h, t.confidences.back(), t.lengths_ft.back(), ts);
        }
      }
      t_track += MsSince(t0);
    }

    if (sampler.in_dense_mode() != was_dense) {
      was_dense = sampler.in_dense_mode();
      Log(cb, "[sampler] frame %lld: %s", static_cast<long long>(frame.index),
          was_dense ? "detection -> dense sampling" : "dropout -> keyframe scan");
    }

    const auto now = Clock::now();
    if (cb.on_preview && now - last_preview > std::chrono::milliseconds(100)) {
      cb.on_preview(frame);
      if (cb.on_preview_detections) cb.on_preview_detections(frame, dets);
      last_preview = now;
    }
    if (cb.on_progress && now - last_progress > std::chrono::milliseconds(250)) {
      cb.on_progress(sampler.stats().sampled_frames, frame.index, info.total_frames,
                     tracker.UniqueSharks(), sampler.in_dense_mode() ? "dense" : "scan");
      last_progress = now;
    }
    if (now - last_log > std::chrono::seconds(2)) {
      const auto n = sampler.stats().sampled_frames;
      Log(cb, "[infer] frame %lld/%lld | sampled %lld | %.1f sampled fps | avg decode %.0f ms, "
              "detect %.0f ms | tracks %zu, sharks %d",
          static_cast<long long>(frame.index), static_cast<long long>(info.total_frames),
          static_cast<long long>(n), n * 1000.0 / MsSince(t_loop), t_decode / n, t_detect / n,
          tracker.tracks().size(), tracker.UniqueSharks());
      last_log = now;
    }
  }
  frame = Frame{};  // release the last decoder buffer before segmentation
  if (clips) clips->Finish();
  const auto sampled = std::max<int64_t>(1, sampler.stats().sampled_frames);
  const int64_t sampled_frames = sampler.stats().sampled_frames;
  result.timings_ms["loop"] = MsSince(t_loop);
  result.timings_ms["decode"] = t_decode;
  result.timings_ms["detect"] = t_detect;
  result.timings_ms["track"] = t_track;
  Log(cb, "[infer] done in %.1f s: %lld sampled frames, %lld seeks | decode wait %.0f ms/frame, "
          "detect %.0f ms/frame | %zu tracks",
      result.timings_ms["loop"] / 1000, static_cast<long long>(sampled),
      static_cast<long long>(sampler.stats().seeks), t_decode / sampled, t_detect / sampled,
      tracker.tracks().size());
  sampler_owner.reset();
  prefetch.reset();  // stops the decode thread; from here `source` is used directly
  source.ReleaseDecoder();  // comes back for each track's best frame
  LogMemory(cb, "detection done");
  if (cancelled_) {
    Log(cb, "[video] cancelled");
    return result;
  }

  // ---- Save what detection found before SAM runs, the stage that needs the most memory. If
  // iOS kills the app during segmentation, the run still has its CSV (box lengths) and clips. ----
  for (const char* d : {"frames", "bounding_boxes", "masks", "detection_results"})
    fs::create_directories(fs::path(req.output_dir) / d);

  for (auto& [id, t] : tracker.tracks()) {
    TrackResult tr{};
    tr.track_id = id;
    tr.best_conf = t.best_conf;
    tr.avg_conf = std::accumulate(t.confidences.begin(), t.confidences.end(), 0.0) /
                  t.confidences.size();
    tr.detections = static_cast<int>(t.confidences.size());
    tr.best_ts_ms = t.best_ts_ms;
    tr.significant = tracker.IsSignificant(t);
    tr.length_ft = t.longest_length_ft;
    result.tracks.push_back(tr);
  }

  // shark_frames/<video>_<id>/: review clip + YOLO training export (encode_track_clips)
  if (clips) {
    const auto t_exp = Clock::now();
    const std::string video_stem = fs::path(video_file).stem().string();
    const fs::path frames_root = fs::path(req.output_dir) / "shark_frames";
    fs::create_directories(frames_root);
    {
      std::ofstream cls(frames_root / "classes.txt");
      for (const char* c : kYoloClassNames) cls << c << '\n';
    }
    for (auto& tr : result.tracks) {
      auto it = clips->histories().find(tr.track_id);
      if (it == clips->histories().end() || it->second.frames.empty()) continue;
      ClipHistory& hist = it->second;
      const Track& t = tracker.tracks().at(tr.track_id);
      const fs::path dir = frames_root / (video_stem + "_" + std::to_string(tr.track_id));
      fs::create_directories(dir);
      std::string meta_frames;
      int longest_index = -1, seq = 0;
      for (const ClipFrame& cf : hist.frames) {
        char name[32];
        std::snprintf(name, sizeof name, "frame_%04d", seq);
        std::error_code move_error;
        fs::rename(cf.path, dir / (std::string(name) + ".jpg"), move_error);
        if (move_error) {
          Log(cb, "[frames] track %d: could not save %s: %s", tr.track_id, name, move_error.message().c_str());
          continue;
        }
        // YOLO label normalized by the SOURCE dims (class 0 = shark; relabelled at upload).
        char label[128];
        std::snprintf(label, sizeof label, "0 %.6f %.6f %.6f %.6f\n", cf.cx / hist.source_width,
                      cf.cy / hist.source_height, cf.w / hist.source_width, cf.h / hist.source_height);
        std::ofstream(dir / (std::string(name) + ".txt")) << label;
        char m[160];
        std::snprintf(m, sizeof m, "%s{\"conf\": %.6f, \"length\": %.6f, \"t_ms\": %.3f}",
                      seq ? ", " : "", cf.conf, cf.length_ft, cf.t_ms);
        meta_frames += m;
        if (longest_index < 0 && std::fabs(cf.t_ms - t.longest_ts_ms) < 1e-6) longest_index = seq;
        ++seq;
      }
      std::ofstream meta(dir / "meta.json");
      meta << "{\"video\": " << JsonString(video_stem) << ", \"track_id\": " << tr.track_id
           << ", \"fps\": 10, \"frame_width\": " << hist.frames.front().width
           << ", \"frame_height\": " << hist.frames.front().height << ", \"longest_index\": ";
      if (longest_index < 0) meta << "null"; else meta << longest_index;
      meta << ", \"class_names\": [";
      for (size_t i = 0; i < std::size(kYoloClassNames); ++i)
        meta << (i ? ", " : "") << JsonString(kYoloClassNames[i]);
      meta << "], \"frames\": [" << meta_frames << "]}";
      tr.clip_dir = dir.string();
      Log(cb, "[frames] track %d: %d frame(s) + YOLO labels -> %s", tr.track_id, seq, dir.string().c_str());
    }
    result.timings_ms["export"] = MsSince(t_exp);
  }

  const std::string csv_path =
      (fs::path(req.output_dir) / "detection_results" / (video_file + ".csv")).string();
  WriteCsv(csv_path, req, tracker, result.tracks);
  result.csv_path = csv_path;

  // ---- Post: SAM on significant tracks + per-track images (save_best_frames). YOLO and SAM
  // never share memory: YOLO goes first, and SAM only exists for the length of this stage. ----
  const bool wants_sam = std::any_of(result.tracks.begin(), result.tracks.end(),
                                     [](const TrackResult& tr) { return tr.significant; });
  struct SamLease {  // unloads on every way out, including cancel and exceptions
    SamSegmenter& sam;
    bool loaded = false;
    void Release() {
      if (loaded) sam.Unload();
      loaded = false;
    }
    ~SamLease() { Release(); }
  } sam_lease{segmenter_};
  if (wants_sam) {
    detector_.Unload();
    LogMemory(cb, "YOLO unloaded");
    if (MemoryFits(kSamWeightsBytes + SamRunBytes(info.width, info.height))) {
      try {
        segmenter_.Load();
        sam_lease.loaded = true;
        LogMemory(cb, "SAM loaded");
      } catch (const std::exception& e) {
        Log(cb, "[sam] could not load SAM, keeping box lengths: %s", e.what());
      }
    } else {
      LogMemory(cb, "not enough memory to load SAM, keeping box lengths");
    }
  }

  const auto t_seg = Clock::now();
  const int n_tracks = static_cast<int>(result.tracks.size());
  int track_i = 0;
  for (TrackResult& tr : result.tracks) {
    const int id = tr.track_id;
    Track& t = tracker.tracks().at(id);
    if (cancelled_) {
      Log(cb, "[video] cancelled during segmentation");
      return result;
    }
    ++track_i;
    char status[48];
    std::snprintf(status, sizeof status, "segmenting track %d/%d", track_i, n_tracks);
    if (cb.on_progress)
      cb.on_progress(sampled_frames, info.total_frames, info.total_frames,
                     tracker.UniqueSharks(), status);

    Frame f;
    if (!source.DecodeExact(t.best_frame_index, &f)) {
      Log(cb, "[frames] track %d: could not re-decode frame %lld, no images written", id,
          static_cast<long long>(t.best_frame_index));
      continue;
    }
    if (f.index != t.best_frame_index) {
      Log(cb, "[frames] track %d: wanted frame %lld, decoder returned %lld", id,
          static_cast<long long>(t.best_frame_index), static_cast<long long>(f.index));
    }
    source.ReleaseDecoder();  // keeps `f`; the buffer pool would otherwise sit under SAM's peak

    const int frame_w = f.width, frame_h = f.height;
    const Box& b = t.best_pos;
    const float x1 = b.cx - b.w / 2, y1 = b.cy - b.h / 2, x2 = b.cx + b.w / 2, y2 = b.cy + b.h / 2;
    const std::string stem = video_file + "_" + std::to_string(id) + ".jpg";

    auto t0 = Clock::now();
    Image rgb = BgraToRgb(f);
    tr.frame_path = (fs::path(req.output_dir) / "frames" / stem).string();
    WriteJpeg(tr.frame_path, rgb);
    double t_jpeg = MsSince(t0);

    const bool run_sam = tr.significant && sam_lease.loaded && MemoryFits(SamRunBytes(frame_w, frame_h));
    SamSegmenter::Input sam_input;
    if (run_sam) sam_input = segmenter_.Preprocess(f);
    f = Frame{};  // `rgb` and `sam_input` have what's left to do; give the 64 MB buffer back

    if (run_sam) {
      try {
        const auto mask = segmenter_.Segment(std::move(sam_input), x1, y1, x2, y2);
        t0 = Clock::now();
        const double px = FindPixelLength(mask, frame_w, frame_h);
        const double t_len = MsSince(t0);
        t.longest_length_ft = px * tracker.PixelSizeM(frame_w, frame_h) * 3.28084;
        const auto& st = segmenter_.last_timings();
        Log(cb, "[sam] track %d: preprocess %.0f ms, encoder %.0f ms, decoder %.0f ms, "
                "mask length %.0f ms -> %.0f px = %.2f ft",
            id, st.preprocess_ms, st.encoder_ms, st.decoder_ms, t_len, px, t.longest_length_ft);

        // Draw the overlay in place and undo it, instead of copying the whole frame.
        t0 = Clock::now();
        const MaskBox box = FindMaskBox(mask, frame_w, frame_h);
        const Image under_mask = box.empty() ? Image{} : CopyRect(rgb, box);
        BlendMask(rgb, mask, 30, 144, 255, 0.5f);
        tr.mask_path = (fs::path(req.output_dir) / "masks" / stem).string();
        WriteJpeg(tr.mask_path, rgb);
        if (!box.empty()) PasteRect(rgb, under_mask, box);
        t_jpeg += MsSince(t0);
      } catch (const std::exception& e) {
        Log(cb, "[sam] track %d: segmentation failed, keeping box length: %s", id, e.what());
      }
      LogMemory(cb, "track segmented");
    } else if (tr.significant) {
      LogMemory(cb, ("track " + std::to_string(id) + ": SAM skipped, keeping box length").c_str());
    } else {
      Log(cb, "[sam] track %d: below thresholds (%d dets, avg conf %.2f) -> no mask", id,
          tr.detections, tr.avg_conf);
    }
    tr.length_ft = t.longest_length_ft;

    t0 = Clock::now();
    // TODO: the Python version also bakes an "ID/conf/length" text label into this image.
    DrawRect(rgb, static_cast<int>(x1), static_cast<int>(y1), static_cast<int>(x2),
             static_cast<int>(y2), 0, 255, 0, 4);
    tr.bbox_path = (fs::path(req.output_dir) / "bounding_boxes" / stem).string();
    WriteJpeg(tr.bbox_path, rgb);
    t_jpeg += MsSince(t0);
    Log(cb, "[write] track %d: images written in %.0f ms", id, t_jpeg);

    WriteCsv(csv_path, req, tracker, result.tracks);  // this track's SAM length survives a kill
  }
  sam_lease.Release();
  result.timings_ms["segment"] = MsSince(t_seg);
  LogMemory(cb, "segmentation done, SAM unloaded");

  result.timings_ms["total"] = MsSince(t_total);
  Log(cb, "[video] %s done in %.1f s (inference %.1f s, segmentation+export %.1f s) -> %s",
      video_file.c_str(), result.timings_ms["total"] / 1000, result.timings_ms["loop"] / 1000,
      result.timings_ms["segment"] / 1000, result.csv_path.c_str());
  if (cb.on_progress)
    cb.on_progress(sampled_frames, info.total_frames, info.total_frames,
                   tracker.UniqueSharks(), "done");
  return result;
}

}  // namespace sharkeye
