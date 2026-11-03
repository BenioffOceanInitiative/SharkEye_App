// ONNX Runtime wrappers for YOLO and SAM. One implementation for all platforms;
// only the execution provider differs (CoreML on Apple, DirectML on Windows), selected
// with #ifdef inside models.cpp.
#pragma once

#include <memory>
#include <string>
#include <vector>

// The CocoaPods/SPM builds ship ORT as onnxruntime.framework; Windows uses a plain include dir.
#if __has_include(<onnxruntime/onnxruntime_cxx_api.h>)
#include <onnxruntime/onnxruntime_cxx_api.h>
#else
#include <onnxruntime_cxx_api.h>
#endif

#include "sharkeye/types.h"

namespace sharkeye {

// Export once from the existing weights:
//   YOLO("model_weights/runs-detect-train-weights-best.pt").export(format="onnx", imgsz=640, nms=True)
// With nms=True the graph ends in NMS and emits [1, 300, 6] = x1,y1,x2,y2,score,class in
// letterboxed 640x640 space, so there's no NMS code to port.
class YoloDetector {
 public:
  explicit YoloDetector(const std::string& onnx_path);
  std::vector<Detection> Detect(const Frame& frame, float conf_threshold);
  void WarmUp();  // MainWindow.setup_model() dummy inference equivalent

  // The pipeline frees YOLO while SAM runs so their memory never stacks. Reloading includes the
  // warm-up, because CoreML compiles the model again.
  void EnsureLoaded();
  void Unload();
  bool loaded() const { return loaded_; }

 private:
  const std::string path_;
  bool loaded_ = false;
  Ort::Env env_;
  Ort::Session session_{nullptr};
  std::vector<float> input_;  // reused 1x3x640x640 buffer — no per-frame allocation
};

// SAM ViT-B split into the two graphs Meta's repo exports: a heavy image encoder (once per
// track's best frame) and a tiny prompt/mask decoder. Constructing one only checks the files
// exist; the pipeline calls Load() after detection and Unload() when segmentation is done.
class SamSegmenter {
 public:
  SamSegmenter(const std::string& encoder_onnx, const std::string& decoder_onnx);
  void Load();
  void Unload();

  // The encoder's input, which is all SAM needs from the frame. Make this, then let the
  // full-resolution frame go before running Segment(), SAM's most memory-hungry step.
  struct Input {
    std::vector<float> image;  // 3 x 1024 x 1024, normalized and padded
    float scale = 1;           // source pixels -> encoder pixels
    int width = 0, height = 0;  // source size
  };
  Input Preprocess(const Frame& frame);
  // Returns a binary mask (height x width, 0/255) for the given xyxy box in source pixels.
  std::vector<uint8_t> Segment(Input input, float x1, float y1, float x2, float y2);

  struct Timings { double preprocess_ms = 0, encoder_ms = 0, decoder_ms = 0; };
  const Timings& last_timings() const { return timings_; }

 private:
  const std::string encoder_path_, decoder_path_;
  Timings timings_;
  Ort::Env env_;
  Ort::Session encoder_{nullptr};
  Ort::Session decoder_{nullptr};
};

// use_accelerator=false forces the CPU EP. SAM uses that: ORT's CoreML EP fragments the
// ViT encoder into ~29 CoreML partitions and ends up far slower than CPU (measured on M2:
// 200 s load + 20-240 s/run vs 0.5 s load + ~4 s/run on CPU). Getting SAM onto the Neural
// Engine means converting it with coremltools and calling Core ML directly instead.
Ort::SessionOptions MakeSessionOptions(bool use_accelerator = true);

}  // namespace sharkeye
