#include "sharkeye/prefetching_frame_source.h"

#if defined(_WIN32)
#include <objbase.h>  // Media Foundation is COM: each thread that touches it needs CoInitialize
#endif

namespace sharkeye {

PrefetchingFrameSource::PrefetchingFrameSource(FrameSource& inner, int dense_stride, size_t depth)
    : inner_(inner), info_(inner.Info()), dense_stride_(dense_stride), depth_(depth) {
  inner_.SetKeyframesOnly(keyframes_only_);  // start in a known mode
}

PrefetchingFrameSource::~PrefetchingFrameSource() { Stop(); }

void PrefetchingFrameSource::Start() {
  if (running_) return;
  stop_ = false;
  eos_ = false;
  running_ = true;
  thread_ = std::thread(&PrefetchingFrameSource::DecodeLoop, this);
}

void PrefetchingFrameSource::Stop() {
  if (!running_) return;
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  thread_.join();
  running_ = false;
  queue_.clear();  // decoded-ahead frames are invalid after a seek / mode change
}

bool PrefetchingFrameSource::SeekToKeyframeAtOrBefore(int64_t frame_index) {
  Stop();
  min_index_ = frame_index;
  const bool ok = inner_.SeekToKeyframeAtOrBefore(frame_index);
  Start();
  return ok;
}

void PrefetchingFrameSource::SetKeyframesOnly(bool keyframes_only) {
  if (keyframes_only == keyframes_only_) return;
  Stop();  // the sampler always seeks right after this, which restarts decoding
  keyframes_only_ = keyframes_only;
  inner_.SetKeyframesOnly(keyframes_only);
}

bool PrefetchingFrameSource::Next(Frame* out) {
  Start();  // no-op if already running
  std::unique_lock<std::mutex> lock(mu_);
  cv_.wait(lock, [this] { return !queue_.empty() || eos_; });
  if (queue_.empty()) return false;
  *out = std::move(queue_.front());
  queue_.pop_front();
  lock.unlock();
  cv_.notify_all();  // room for the decode thread to continue
  return true;
}

void PrefetchingFrameSource::DecodeLoop() {
#if defined(_WIN32)
  CoInitializeEx(nullptr, COINIT_MULTITHREADED);
#endif
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [this] { return stop_ || queue_.size() < depth_; });
      if (stop_) break;
    }
    Frame f;
    if (!inner_.Next(&f)) {
      std::lock_guard<std::mutex> lock(mu_);
      eos_ = true;
      cv_.notify_all();
      break;
    }
    // Same filter the sampler applies (its `want_`), applied early so skipped frames release
    // their decoder buffer here instead of occupying queue slots. Only this thread writes
    // min_index_ while running; Seek writes it while stopped.
    if (f.index < min_index_) continue;
    if (!keyframes_only_) min_index_ = f.index + dense_stride_;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_) break;
      queue_.push_back(std::move(f));
    }
    cv_.notify_all();
  }
#if defined(_WIN32)
  CoUninitialize();
#endif
}

}  // namespace sharkeye
