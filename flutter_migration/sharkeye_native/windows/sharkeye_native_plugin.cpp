// Windows Flutter plugin (not yet compiled on a Windows machine; see qt_app/TODO.md). Same responsibilities as the Swift plugin:
// own the worker thread, translate Pigeon types <-> core types, hop results to the
// platform thread, feed the preview texture.
#include "sharkeye_native_plugin.h"

#include <mfapi.h>
#include <objbase.h>
#include <windows.h>

#include <cstdio>
#include <fstream>

#include "sharkeye/clip_history.h"
#include "sharkeye/frame_source_factory.h"
#include "sharkeye/image_util.h"

namespace sharkeye {
namespace {

constexpr UINT kRunPlatformTasks = WM_APP + 0x5E;
constexpr int kPreviewWidth = 960;  // preview doesn't need 5.3K

std::wstring Utf8ToWide(const std::string& s) {
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
  std::wstring w(n - 1, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
  return w;
}

}  // namespace

void SharkeyeNativePlugin::RegisterWithRegistrar(flutter::PluginRegistrarWindows* registrar) {
  auto plugin = std::make_unique<SharkeyeNativePlugin>(registrar);
  SharkeyeHostApi::SetUp(registrar->messenger(), plugin.get());
  registrar->AddPlugin(std::move(plugin));
}

SharkeyeNativePlugin::SharkeyeNativePlugin(flutter::PluginRegistrarWindows* registrar)
    : registrar_(registrar),
      events_(std::make_unique<SharkeyeEventsApi>(registrar->messenger())) {
  MFStartup(MF_VERSION);
  window_proc_id_ = registrar_->RegisterTopLevelWindowProcDelegate(
      [this](HWND h, UINT m, WPARAM w, LPARAM l) { return HandleWindowProc(h, m, w, l); });
}

SharkeyeNativePlugin::~SharkeyeNativePlugin() {
  if (pipeline_) pipeline_->Cancel();
  if (worker_.joinable()) worker_.join();
  registrar_->UnregisterTopLevelWindowProcDelegate(window_proc_id_);
  MFShutdown();
}

void SharkeyeNativePlugin::RunOnPlatformThread(std::function<void()> task) {
  {
    std::lock_guard<std::mutex> lock(task_mutex_);
    platform_tasks_.push(std::move(task));
  }
  HWND root = GetAncestor(registrar_->GetView()->GetNativeWindow(), GA_ROOT);
  PostMessage(root, kRunPlatformTasks, 0, 0);
}

std::optional<LRESULT> SharkeyeNativePlugin::HandleWindowProc(HWND, UINT message, WPARAM, LPARAM) {
  if (message != kRunPlatformTasks) return std::nullopt;
  std::queue<std::function<void()>> tasks;
  {
    std::lock_guard<std::mutex> lock(task_mutex_);
    std::swap(tasks, platform_tasks_);
  }
  while (!tasks.empty()) {
    tasks.front()();
    tasks.pop();
  }
  return 0;
}

void SharkeyeNativePlugin::LoadModels(const std::string& det, const std::string& enc,
                                      const std::string& dec,
                                      std::function<void(std::optional<FlutterError>)> result) {
  if (worker_.joinable()) worker_.join();
  worker_ = std::thread([=, this] {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    std::optional<FlutterError> err;
    try {
      detector_ = std::make_unique<YoloDetector>(det);
      detector_->WarmUp();
      segmenter_ = std::make_unique<SamSegmenter>(enc, dec);
      pipeline_ = std::make_unique<Pipeline>(*detector_, *segmenter_);
    } catch (const std::exception& e) {
      err = FlutterError("load_failed", e.what());
    }
    CoUninitialize();
    RunOnPlatformThread([result, err] { result(err); });
  });
}

void SharkeyeNativePlugin::ProbeVideos(
    const flutter::EncodableList& paths,
    std::function<void(ErrorOr<flutter::EncodableList> reply)> result) {
  std::vector<std::string> list;
  for (const auto& v : paths) list.push_back(std::get<std::string>(v));
  std::thread([this, list, result] {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    flutter::EncodableList out;
    for (const auto& path : list) {
      VideoProbe p(path, false, 0, 0, 0.0, 0);
      try {
        auto src = OpenFrameSource(path);
        const auto info = src->Info();
        p.set_width(info.width);
        p.set_height(info.height);
        p.set_fps(info.fps);
        p.set_frames(info.total_frames);
        p.set_ok(info.width > 0 && info.height > 0);
        if (!p.ok()) p.set_error("Could not read the video dimensions");
      } catch (const std::exception& e) {
        p.set_error(e.what());
      }
      out.push_back(flutter::CustomEncodableValue(p));
    }
    CoUninitialize();
    RunOnPlatformThread([result, out] { result(out); });
  }).detach();
}

ErrorOr<std::string> SharkeyeNativePlugin::StartProcessing(const ProcessRequest& r) {
  if (!pipeline_) return FlutterError("not_ready", "call loadModels first");
  if (worker_.joinable()) worker_.join();  // one video at a time (the Dart side queues)

  static int counter = 0;
  const std::string job_id = "job-" + std::to_string(++counter);

  RunRequest req;
  req.video_path = r.video_path();
  req.output_dir = r.output_dir();
  req.drone_name = r.drone().drone_name();
  req.flight_location = r.flight_location();
  req.altitude_m = r.drone().altitude_m();
  req.fov_radians = r.drone().fov_radians();
  req.confidence_threshold = r.confidence_threshold();
  req.min_frames = static_cast<int>(r.min_frames());
  req.export_shark_frames = r.export_shark_frames();

  worker_ = std::thread([this, req, job_id] {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);  // Media Foundation is COM
    try {
      auto source_ptr = OpenFrameSource(req.video_path);
      FrameSource& source = *source_ptr;
      Callbacks cb;
      cb.on_progress = [this, job_id](int64_t s, int64_t cur, int64_t tot, int sharks,
                                      const char* status) {
        ProgressEvent ev(job_id, s, cur, tot, sharks, status);
        RunOnPlatformThread([this, ev] { events_->OnProgress(ev, [] {}, [](auto) {}); });
      };
      cb.on_preview = [this](const Frame& f) { PushPreview(f); };
      cb.on_preview_detections = [this, job_id](const Frame& f, const std::vector<Detection>& dets) {
        flutter::EncodableList boxes;
        for (const auto& d : dets) {
          for (double v : {double(d.cx), double(d.cy), double(d.w), double(d.h), double(d.conf)}) boxes.push_back(v);
        }
        PreviewDetections pd(job_id, f.width, f.height, boxes);
        RunOnPlatformThread([this, pd] { events_->OnPreviewDetections(pd, [] {}, [](auto) {}); });
      };
      cb.on_log = [this](const std::string& line) {
        OutputDebugStringA(("[SharkEye] " + line + "\n").c_str());
        RunOnPlatformThread([this, line] { events_->OnLog(line, [] {}, [](auto) {}); });
      };

      RunResult res = pipeline_->Run(source, req, cb);

      flutter::EncodableList tracks;
      for (const auto& t : res.tracks) {
        TrackSummary ts(t.track_id, t.length_ft, t.best_conf, t.avg_conf, t.detections,
                        static_cast<int64_t>(t.best_ts_ms), t.significant, t.frame_path,
                        t.bbox_path);
        if (!t.mask_path.empty()) ts.set_mask_path(t.mask_path);
        if (!t.clip_dir.empty()) ts.set_clip_dir(t.clip_dir);
        tracks.push_back(flutter::CustomEncodableValue(ts));
      }
      flutter::EncodableMap timings;
      for (const auto& [k, v] : res.timings_ms) timings[flutter::EncodableValue(k)] = v;
      VideoResult vr(job_id, req.video_path, res.csv_path, tracks, timings);
      RunOnPlatformThread([this, vr] { events_->OnVideoComplete(vr, [] {}, [](auto) {}); });
    } catch (const std::exception& e) {
      std::string msg = e.what();
      RunOnPlatformThread([this, job_id, msg] { events_->OnError(job_id, msg, [] {}, [](auto) {}); });
    }
    CoUninitialize();
  });
  return job_id;
}

void SharkeyeNativePlugin::ExtractClipFrames(const std::string& video_path, const std::string& out_dir,
                                             int64_t max_width, int64_t max_height,
                                             std::function<void(ErrorOr<int64_t> reply)> result) {
  std::thread([this, video_path, out_dir, max_width, max_height, result] {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    int64_t n = 0;
    std::string err;
    try {
      CreateDirectoryW(Utf8ToWide(out_dir).c_str(), nullptr);
      auto src = OpenFrameSource(video_path);
      src->SetKeyframesOnly(false);
      src->SeekToKeyframeAtOrBefore(0);
      Frame f;
      while (src->Next(&f)) {
        int w = 0, h = 0;
        const auto jpeg = EncodeJpegFit(f, static_cast<int>(max_width), static_cast<int>(max_height), 85, &w, &h);
        char name[32];
        std::snprintf(name, sizeof name, "\\frame_%04lld.jpg", static_cast<long long>(n));
        std::ofstream(Utf8ToWide(out_dir + name), std::ios::binary)
            .write(reinterpret_cast<const char*>(jpeg.data()), static_cast<std::streamsize>(jpeg.size()));
        f = Frame{};
        ++n;
      }
    } catch (const std::exception& e) {
      err = e.what();
    }
    CoUninitialize();
    RunOnPlatformThread([result, n, err] {
      if (err.empty()) result(n);
      else result(FlutterError("decode_failed", err));
    });
  }).detach();
}

// QSettings("BOSL", "SharkEye_App") on Windows: HKEY_CURRENT_USER\Software\BOSL\SharkEye_App,
// one REG_SZ per key (Python writes strings; DWORDs written by other tools are stringified).
static std::wstring PrefsKey(const std::string& org, const std::string& app) {
  return L"Software\\" + Utf8ToWide(org) + L"\\" + Utf8ToWide(app);
}

static std::string WideToUtf8(const std::wstring& w) {
  if (w.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
  std::string s(n, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
  return s;
}

ErrorOr<flutter::EncodableMap> SharkeyeNativePlugin::LoadPreferences(const std::string& organization,
                                                                     const std::string& application) {
  flutter::EncodableMap out;
  HKEY key;
  if (RegOpenKeyExW(HKEY_CURRENT_USER, PrefsKey(organization, application).c_str(), 0, KEY_READ, &key) != ERROR_SUCCESS)
    return out;
  for (DWORD i = 0;; ++i) {
    wchar_t name[512];
    DWORD name_len = 512, type = 0, data_len = 0;
    if (RegEnumValueW(key, i, name, &name_len, nullptr, &type, nullptr, &data_len) != ERROR_SUCCESS) break;
    std::vector<BYTE> data(data_len + 2, 0);
    name_len = 512;
    if (RegEnumValueW(key, i, name, &name_len, nullptr, &type, data.data(), &data_len) != ERROR_SUCCESS) continue;
    std::string value;
    if (type == REG_SZ || type == REG_EXPAND_SZ) value = WideToUtf8(reinterpret_cast<wchar_t*>(data.data()));
    else if (type == REG_DWORD) value = std::to_string(*reinterpret_cast<DWORD*>(data.data()));
    else continue;
    out[flutter::EncodableValue(WideToUtf8(name))] = flutter::EncodableValue(value);
  }
  RegCloseKey(key);
  return out;
}

std::optional<FlutterError> SharkeyeNativePlugin::SetPreference(const std::string& organization,
                                                                const std::string& application,
                                                                const std::string& name,
                                                                const std::string* value) {
  HKEY key;
  if (RegCreateKeyExW(HKEY_CURRENT_USER, PrefsKey(organization, application).c_str(), 0, nullptr, 0,
                      KEY_WRITE, nullptr, &key, nullptr) != ERROR_SUCCESS)
    return FlutterError("prefs", "could not open the settings registry key");
  const std::wstring wname = Utf8ToWide(name);
  if (value == nullptr) {
    RegDeleteValueW(key, wname.c_str());
  } else {
    const std::wstring w = Utf8ToWide(*value);
    RegSetValueExW(key, wname.c_str(), 0, REG_SZ, reinterpret_cast<const BYTE*>(w.c_str()),
                   static_cast<DWORD>((w.size() + 1) * sizeof(wchar_t)));
  }
  RegCloseKey(key);
  return std::nullopt;
}

std::optional<FlutterError> SharkeyeNativePlugin::Cancel(const std::string&) {
  if (pipeline_) pipeline_->Cancel();
  return std::nullopt;
}

ErrorOr<int64_t> SharkeyeNativePlugin::CreatePreviewTexture() {
  // PixelBufferTexture = Flutter copies our RGBA bytes to the GPU each frame. For a 960px
  // preview at 10 Hz that's ~2 MB/frame — negligible. (GpuSurfaceTexture with a shared
  // D3D11 handle is the zero-copy option if you ever want a full-res live view.)
  texture_ = std::make_unique<flutter::TextureVariant>(
      flutter::PixelBufferTexture([this](size_t, size_t) -> const FlutterDesktopPixelBuffer* {
        std::lock_guard<std::mutex> lock(preview_mutex_);
        return preview_rgba_.empty() ? nullptr : &preview_desc_;
      }));
  texture_id_ = registrar_->texture_registrar()->RegisterTexture(texture_.get());
  return texture_id_;
}

std::optional<FlutterError> SharkeyeNativePlugin::DisposePreviewTexture(int64_t id) {
  registrar_->texture_registrar()->UnregisterTexture(id);
  texture_id_ = -1;
  return std::nullopt;
}

void SharkeyeNativePlugin::PushPreview(const Frame& f) {
  if (texture_id_ < 0) return;
  // Worker thread: downscale + BGRA->RGBA once here (~1 ms), not in Dart.
  const int h = f.height * kPreviewWidth / f.width;
  Image small = ResizeBgra(f, kPreviewWidth, h);
  for (size_t i = 0; i < small.data.size(); i += 4) std::swap(small.data[i], small.data[i + 2]);
  {
    std::lock_guard<std::mutex> lock(preview_mutex_);
    preview_rgba_ = std::move(small.data);
    preview_desc_.buffer = preview_rgba_.data();
    preview_desc_.width = kPreviewWidth;
    preview_desc_.height = h;
  }
  registrar_->texture_registrar()->MarkTextureFrameAvailable(texture_id_);
}

}  // namespace sharkeye
