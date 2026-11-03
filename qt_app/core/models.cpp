// ONNX Runtime inference shared by iPadOS, macOS and Windows.
#include "sharkeye/models.h"

#include "sharkeye/image_util.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <stdexcept>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#if __has_include(<onnxruntime/coreml_provider_factory.h>)
#include <onnxruntime/coreml_provider_factory.h>
#else
#include <coreml_provider_factory.h>
#endif
#endif
#if defined(_WIN32)
#include <dml_provider_factory.h>
#endif

namespace sharkeye {
namespace {

constexpr int kInput = 640;
constexpr float kLetterboxPad = 114.f / 255.f;

#if defined(_WIN32)
std::wstring OrtPath(const std::string& s) { return std::wstring(s.begin(), s.end()); }
#else
const std::string& OrtPath(const std::string& s) { return s; }
#endif

}  // namespace

Ort::SessionOptions MakeSessionOptions(bool use_accelerator) {
  Ort::SessionOptions so;
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  if (!use_accelerator) return so;
#if defined(__APPLE__) && !TARGET_OS_SIMULATOR
  // CoreML EP: runs on the Neural Engine / GPU on both iPad (M5) and Mac. Same .onnx file.
  // (Skipped in the iOS Simulator: no Neural Engine/GPU there, so plain CPU is faster.)
  // (Flag-based API: available in every ORT release that ships on CocoaPods.)
  Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_CoreML(
      so, COREML_FLAG_CREATE_MLPROGRAM | COREML_FLAG_ONLY_ALLOW_STATIC_INPUT_SHAPES));
#elif defined(_WIN32)
  // DirectML EP: any DX12 GPU (NVIDIA/AMD/Intel). Required settings for DML:
  so.DisableMemPattern();
  so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
  Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(so, /*device_id=*/0));
#endif
  return so;
}

// ---------------------------------------------------------------- YOLO

YoloDetector::YoloDetector(const std::string& onnx_path)
    : path_(onnx_path), env_(ORT_LOGGING_LEVEL_WARNING, "sharkeye-yolo"), input_(3 * kInput * kInput) {
  session_ = Ort::Session(env_, OrtPath(path_).c_str(), MakeSessionOptions());
  loaded_ = true;
}

void YoloDetector::EnsureLoaded() {
  if (loaded_) return;
  input_.resize(3 * kInput * kInput);
  session_ = Ort::Session(env_, OrtPath(path_).c_str(), MakeSessionOptions());
  loaded_ = true;
  WarmUp();
}

void YoloDetector::Unload() {
  session_ = Ort::Session{nullptr};
  std::vector<float>().swap(input_);
  loaded_ = false;
}

void YoloDetector::WarmUp() {
  // CoreML compiles the model on first run (can take seconds) — do it before the first video.
  std::fill(input_.begin(), input_.end(), kLetterboxPad);
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<int64_t, 4> shape{1, 3, kInput, kInput};
  auto t = Ort::Value::CreateTensor<float>(mem, input_.data(), input_.size(), shape.data(), 4);
  const char* in[] = {"images"};
  const char* out[] = {"output0"};
  session_.Run(Ort::RunOptions{nullptr}, in, &t, 1, out, 1);
}

std::vector<Detection> YoloDetector::Detect(const Frame& frame, float conf_threshold) {
  // Letterbox: scale the long side to 640, center, pad with 114 (Ultralytics convention).
  const float scale = std::min(static_cast<float>(kInput) / frame.width,
                               static_cast<float>(kInput) / frame.height);
  const int nw = static_cast<int>(std::round(frame.width * scale));
  const int nh = static_cast<int>(std::round(frame.height * scale));
  const int padx = (kInput - nw) / 2, pady = (kInput - nh) / 2;

  // If profiling shows this downscale matters, move it into the platform FrameSource
  // (vImage / VTPixelTransferSession on Apple, the MF video processor on Windows).
  const Image small = ResizeBgra(frame, nw, nh);

  // BGRA HWC uint8 -> RGB CHW float [0,1] into the reused input buffer.
  std::fill(input_.begin(), input_.end(), kLetterboxPad);
  float* r = input_.data();
  float* g = r + kInput * kInput;
  float* b = g + kInput * kInput;
  for (int y = 0; y < nh; ++y) {
    const uint8_t* row = small.data.data() + static_cast<size_t>(y) * nw * 4;
    const int o = (y + pady) * kInput + padx;
    for (int x = 0; x < nw; ++x) {
      b[o + x] = row[4 * x + 0] / 255.f;
      g[o + x] = row[4 * x + 1] / 255.f;
      r[o + x] = row[4 * x + 2] / 255.f;
    }
  }

  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<int64_t, 4> shape{1, 3, kInput, kInput};
  auto tensor = Ort::Value::CreateTensor<float>(mem, input_.data(), input_.size(), shape.data(), 4);
  const char* in[] = {"images"};
  const char* out[] = {"output0"};
  auto outputs = session_.Run(Ort::RunOptions{nullptr}, in, &tensor, 1, out, 1);

  // [1, N, 6]: x1, y1, x2, y2, score, class — letterboxed coords -> source pixels, xywh-center.
  const float* o = outputs[0].GetTensorData<float>();
  const auto n = outputs[0].GetTensorTypeAndShapeInfo().GetShape()[1];
  std::vector<Detection> dets;
  for (int64_t i = 0; i < n; ++i, o += 6) {
    if (o[4] < conf_threshold) continue;
    const float x1 = (o[0] - padx) / scale, y1 = (o[1] - pady) / scale;
    const float x2 = (o[2] - padx) / scale, y2 = (o[3] - pady) / scale;
    dets.push_back({(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, o[4]});
  }
  return dets;
}

// ---------------------------------------------------------------- SAM

SamSegmenter::SamSegmenter(const std::string& encoder_onnx, const std::string& decoder_onnx)
    : encoder_path_(encoder_onnx),
      decoder_path_(decoder_onnx),
      env_(ORT_LOGGING_LEVEL_WARNING, "sharkeye-sam") {
  // Report a missing file when the models are set up, not after detection has finished.
  for (const std::string* path : {&encoder_path_, &decoder_path_}) {
    if (!std::filesystem::exists(*path)) throw std::runtime_error("Model file not found: " + *path);
  }
}

void SamSegmenter::Load() {
  // On the encoder, graph optimization and the memory pattern cost far more memory than they
  // return in speed. Measured over 10 runs at 5.3K (M2, per-head encoder from export_models.py):
  // peak 3,099 MB with the defaults, 1,352 MB with both off, same encoder time. Masks can differ
  // by rounding on boundary pixels; lengths were unchanged. The small decoder keeps the defaults.
  Ort::SessionOptions encoder_options = MakeSessionOptions(false);
  encoder_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
  encoder_options.DisableMemPattern();
  encoder_ = Ort::Session(env_, OrtPath(encoder_path_).c_str(), encoder_options);
  decoder_ = Ort::Session(env_, OrtPath(decoder_path_).c_str(), MakeSessionOptions(false));
}

void SamSegmenter::Unload() {
  encoder_ = Ort::Session{nullptr};
  decoder_ = Ort::Session{nullptr};
}

using SamClock = std::chrono::steady_clock;
static double SamMsSince(SamClock::time_point t) {
  return std::chrono::duration<double, std::milli>(SamClock::now() - t).count();
}

SamSegmenter::Input SamSegmenter::Preprocess(const Frame& frame) {
  const auto t0 = SamClock::now();

  // Encoder: RGB, long side -> 1024, ImageNet-normalized, zero-padded to 1024x1024.
  constexpr int kSam = 1024;
  const float s = static_cast<float>(kSam) / std::max(frame.width, frame.height);
  const int rw = static_cast<int>(std::lround(frame.width * s));
  const int rh = static_cast<int>(std::lround(frame.height * s));
  const Image resized = ResizeBgra(frame, rw, rh);  // BGRA; channels swapped to RGB below

  static const float mean[3] = {123.675f, 116.28f, 103.53f};
  static const float stdv[3] = {58.395f, 57.12f, 57.375f};
  Input input;
  input.scale = s;
  input.width = frame.width;
  input.height = frame.height;
  std::vector<float>& img = input.image;
  img.assign(3 * kSam * kSam, 0.f);
  for (int y = 0; y < rh; ++y)
    for (int x = 0; x < rw; ++x) {
      const uint8_t* px = resized.data.data() + (static_cast<size_t>(y) * rw + x) * 4;
      const uint8_t rgb[3] = {px[2], px[1], px[0]};  // SAM wants RGB (Python fixed a BGR bug here)
      for (int c = 0; c < 3; ++c)
        img[c * kSam * kSam + y * kSam + x] = (rgb[c] - mean[c]) / stdv[c];
    }

  timings_.preprocess_ms = SamMsSince(t0);
  return input;
}

std::vector<uint8_t> SamSegmenter::Segment(Input input, float x1, float y1, float x2, float y2) {
  constexpr int kSam = 1024;
  const float s = input.scale;
  auto t0 = SamClock::now();
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<int64_t, 4> ishape{1, 3, kSam, kSam};
  auto img_t = Ort::Value::CreateTensor<float>(mem, input.image.data(), input.image.size(), ishape.data(), 4);
  const char* enc_in[] = {"image"};
  const char* enc_out[] = {"image_embeddings"};
  auto emb = encoder_.Run(Ort::RunOptions{nullptr}, enc_in, &img_t, 1, enc_out, 1);
  timings_.encoder_ms = SamMsSince(t0);
  t0 = SamClock::now();

  // Decoder: box prompt = two corner points with labels 2 and 3 (SAM convention).
  std::array<float, 4> coords{x1 * s, y1 * s, x2 * s, y2 * s};
  std::array<float, 2> labels{2.f, 3.f};
  std::vector<float> mask_in(256 * 256, 0.f);
  std::array<float, 1> has_mask{0.f};
  std::array<float, 2> orig{static_cast<float>(input.height), static_cast<float>(input.width)};

  std::array<int64_t, 3> cshape{1, 2, 2};
  std::array<int64_t, 2> lshape{1, 2};
  std::array<int64_t, 4> mshape{1, 1, 256, 256};
  std::array<int64_t, 1> hshape{1};
  std::array<int64_t, 1> oshape{2};
  std::vector<Ort::Value> dec_inputs;
  dec_inputs.push_back(std::move(emb[0]));
  dec_inputs.push_back(Ort::Value::CreateTensor<float>(mem, coords.data(), 4, cshape.data(), 3));
  dec_inputs.push_back(Ort::Value::CreateTensor<float>(mem, labels.data(), 2, lshape.data(), 2));
  dec_inputs.push_back(Ort::Value::CreateTensor<float>(mem, mask_in.data(), mask_in.size(), mshape.data(), 4));
  dec_inputs.push_back(Ort::Value::CreateTensor<float>(mem, has_mask.data(), 1, hshape.data(), 1));
  dec_inputs.push_back(Ort::Value::CreateTensor<float>(mem, orig.data(), 2, oshape.data(), 1));
  const char* dec_in[] = {"image_embeddings", "point_coords", "point_labels",
                          "mask_input", "has_mask_input", "orig_im_size"};
  const char* dec_out[] = {"masks"};
  auto masks = decoder_.Run(Ort::RunOptions{nullptr}, dec_in, dec_inputs.data(), 6, dec_out, 1);
  timings_.decoder_ms = SamMsSince(t0);

  // masks: [1, 1, H, W] logits at original resolution.
  const float* m = masks[0].GetTensorData<float>();
  std::vector<uint8_t> out(static_cast<size_t>(input.width) * input.height);
  for (size_t i = 0; i < out.size(); ++i) out[i] = m[i] > 0.f ? 255 : 0;
  return out;
}

}  // namespace sharkeye
