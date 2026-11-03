// SKETCH — Windows Flutter plugin (counterpart of darwin/Classes/SharkeyeNativePlugin.swift).
#pragma once

#include <flutter/plugin_registrar_windows.h>
#include <flutter/texture_registrar.h>

#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#include "messages.g.h"  // Pigeon-generated
#include "sharkeye/pipeline.h"

namespace sharkeye {

class SharkeyeNativePlugin : public flutter::Plugin, public SharkeyeHostApi {
 public:
  static void RegisterWithRegistrar(flutter::PluginRegistrarWindows* registrar);

  explicit SharkeyeNativePlugin(flutter::PluginRegistrarWindows* registrar);
  ~SharkeyeNativePlugin() override;

  // SharkeyeHostApi (Pigeon-generated pure virtuals)
  void LoadModels(const std::string& detector_onnx, const std::string& sam_encoder_onnx,
                  const std::string& sam_decoder_onnx,
                  std::function<void(std::optional<FlutterError> reply)> result) override;
  void ProbeVideos(const flutter::EncodableList& paths,
                   std::function<void(ErrorOr<flutter::EncodableList> reply)> result) override;
  ErrorOr<std::string> StartProcessing(const ProcessRequest& request) override;
  std::optional<FlutterError> Cancel(const std::string& job_id) override;
  ErrorOr<int64_t> CreatePreviewTexture() override;
  std::optional<FlutterError> DisposePreviewTexture(int64_t texture_id) override;
  void ExtractClipFrames(const std::string& video_path, const std::string& out_dir, int64_t max_width,
                         int64_t max_height, std::function<void(ErrorOr<int64_t> reply)> result) override;
  ErrorOr<flutter::EncodableMap> LoadPreferences(const std::string& organization,
                                                 const std::string& application) override;
  std::optional<FlutterError> SetPreference(const std::string& organization, const std::string& application,
                                            const std::string& key, const std::string* value) override;

 private:
  // Win32 has no DispatchQueue.main — post a window message and drain a task queue.
  void RunOnPlatformThread(std::function<void()> task);
  std::optional<LRESULT> HandleWindowProc(HWND, UINT message, WPARAM, LPARAM);
  void PushPreview(const Frame& frame);

  flutter::PluginRegistrarWindows* registrar_;
  int window_proc_id_ = -1;
  std::unique_ptr<SharkeyeEventsApi> events_;

  std::unique_ptr<YoloDetector> detector_;
  std::unique_ptr<SamSegmenter> segmenter_;
  std::unique_ptr<Pipeline> pipeline_;
  std::thread worker_;

  std::mutex task_mutex_;
  std::queue<std::function<void()>> platform_tasks_;

  // Preview: CPU pixel buffer texture (RGBA). See PushPreview for why it's downscaled.
  std::unique_ptr<flutter::TextureVariant> texture_;
  int64_t texture_id_ = -1;
  std::mutex preview_mutex_;
  std::vector<uint8_t> preview_rgba_;
  FlutterDesktopPixelBuffer preview_desc_{};
};

}  // namespace sharkeye
