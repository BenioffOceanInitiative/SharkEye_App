#include "sharkeye/clip_history.h"

#include "sharkeye/image_util.h"

#include <algorithm>
#include <filesystem>
#include <fstream>

#include "third_party/stb_image_write.h"

namespace sharkeye {

std::vector<uint8_t> EncodeJpegFit(const Frame& f, int max_w, int max_h, int quality, int* out_w,
                                   int* out_h) {
  int w = f.width, h = f.height;
  Image rgb;
  if (w > max_w || h > max_h) {
    const double s = std::min(static_cast<double>(max_w) / w, static_cast<double>(max_h) / h);
    w = std::max(1, static_cast<int>(w * s + 0.5));
    h = std::max(1, static_cast<int>(h * s + 0.5));
    const Image small = ResizeBgra(f, w, h);
    rgb = BgraToRgb(small.data.data(), w, h, w * 4);
  } else {
    rgb = BgraToRgb(f);
  }
  std::vector<uint8_t> out;
  out.reserve(static_cast<size_t>(w) * h / 4);
  auto sink = [](void* ctx, void* data, int n) {
    auto* v = static_cast<std::vector<uint8_t>*>(ctx);
    v->insert(v->end(), static_cast<uint8_t*>(data), static_cast<uint8_t*>(data) + n);
  };
  stbi_write_jpg_to_func(sink, &out, w, h, 3, rgb.data.data(), quality);
  if (out_w) *out_w = w;
  if (out_h) *out_h = h;
  return out;
}

AsyncClipEncoder::AsyncClipEncoder(std::string spill_dir, size_t queue_depth, int jpeg_quality)
    : spill_dir_(std::move(spill_dir)), depth_(queue_depth), quality_(jpeg_quality) {
  std::error_code ec;
  std::filesystem::create_directories(spill_dir_, ec);
  thread_ = std::thread([this] { Loop(); });  // last: Loop() uses the members above
}

AsyncClipEncoder::~AsyncClipEncoder() { Finish(); }

void AsyncClipEncoder::Submit(int track_id, const Frame& frame, float cx, float cy, float w, float h,
                              float conf, double length_ft, double t_ms) {
  std::unique_lock<std::mutex> lk(mu_);
  cv_pop_.wait(lk, [&] { return stop_ || queue_.size() < depth_; });
  if (stop_) return;
  queue_.push_back(Job{track_id, frame, cx, cy, w, h, conf, length_ft, t_ms});
  cv_push_.notify_one();
}

void AsyncClipEncoder::Finish() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) {
      if (thread_.joinable()) thread_.join();
      return;
    }
    stop_ = true;
    cv_push_.notify_all();
    cv_pop_.notify_all();
  }
  if (thread_.joinable()) thread_.join();
}

void AsyncClipEncoder::Loop() {
  for (;;) {
    Job job;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_push_.wait(lk, [&] { return stop_ || !queue_.empty(); });
      if (queue_.empty()) return;  // stop_ && drained
      job = std::move(queue_.front());
      queue_.pop_front();
      cv_pop_.notify_one();
    }
    ClipFrame cf;
    const std::vector<uint8_t> jpeg = EncodeJpegFit(job.frame, kMaxW, kMaxH, quality_, &cf.width, &cf.height);
    cf.cx = job.cx; cf.cy = job.cy; cf.w = job.w; cf.h = job.h;
    cf.conf = job.conf; cf.length_ft = job.length_ft; cf.t_ms = job.t_ms;
    ClipHistory& hist = histories_[job.track_id];
    hist.source_width = job.frame.width;
    hist.source_height = job.frame.height;
    job.frame = Frame{};  // release the decoder buffer as soon as it's encoded
    cf.path = (std::filesystem::path(spill_dir_) /
               (std::to_string(job.track_id) + "_" + std::to_string(hist.next_file++) + ".jpg")).string();
    std::ofstream out(cf.path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(jpeg.data()), static_cast<std::streamsize>(jpeg.size()));
    if (!out.good()) continue;  // disk full: the clip is one frame shorter
    hist.frames.push_back(std::move(cf));
    if (hist.frames.size() > kMaxFramesPerTrack) {
      std::error_code ec;
      std::filesystem::remove(hist.frames.front().path, ec);
      hist.frames.pop_front();
    }
  }
}

}  // namespace sharkeye
