// SKETCH — not compiled. Media Foundation decode for Windows.
//
// Two Windows-specific wrinkles the Apple side doesn't have:
//  1. IMFSourceReader has no "skip non-keyframes" switch (no PyAV skip_frame='NONKEY').
//     Scan mode instead "seek-hops": SetCurrentPosition lands on the keyframe at/before the
//     target and we read exactly one frame, so only keyframes get decoded. Same effect,
//     more seeks — still far cheaper than decoding every frame.
//  2. HEVC decode needs Microsoft's "HEVC Video Extensions" (Store) on many machines. If
//     that's a deployment problem, swap this file for an FFmpeg/libavcodec source with
//     d3d11va hwaccel — i.e. exactly what PyAV does today. The shared core doesn't change.
#include "mf_frame_source.h"

#include <cmath>
#include <memory>
#include <stdexcept>

#pragma comment(lib, "mfplat.lib")
#pragma comment(lib, "mfreadwrite.lib")
#pragma comment(lib, "mfuuid.lib")
#pragma comment(lib, "d3d11.lib")

using Microsoft::WRL::ComPtr;

namespace sharkeye {
namespace {
void Check(HRESULT hr, const char* what) {
  if (FAILED(hr)) throw std::runtime_error(what);
}
constexpr DWORD kVideo = static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM);
}  // namespace

MFFrameSource::MFFrameSource(const std::wstring& path) {
  // (MFStartup(MF_VERSION) is called once in the plugin constructor.)
  Check(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr,
                          D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                          nullptr, 0, D3D11_SDK_VERSION, &device_, nullptr, nullptr),
        "D3D11CreateDevice");
  ComPtr<ID3D10Multithread> mt;
  device_.As(&mt);
  mt->SetMultithreadProtected(TRUE);

  UINT token = 0;
  Check(MFCreateDXGIDeviceManager(&token, &dxgi_manager_), "MFCreateDXGIDeviceManager");
  Check(dxgi_manager_->ResetDevice(device_.Get(), token), "ResetDevice");

  ComPtr<IMFAttributes> attrs;
  MFCreateAttributes(&attrs, 4);
  attrs->SetUnknown(MF_SOURCE_READER_D3D_MANAGER, dxgi_manager_.Get());   // GPU decode
  attrs->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, TRUE);
  attrs->SetUINT32(MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, TRUE);  // GPU NV12/P010 -> RGB32
  Check(MFCreateSourceReaderFromURL(path.c_str(), attrs.Get(), &reader_), "open video");

  // Ask for RGB32 (memory order B,G,R,X == the core's BGRA).
  ComPtr<IMFMediaType> out;
  MFCreateMediaType(&out);
  out->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
  out->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
  Check(reader_->SetCurrentMediaType(kVideo, nullptr, out.Get()),
        "no decoder for this codec (HEVC Video Extensions missing?)");

  ComPtr<IMFMediaType> actual;
  reader_->GetCurrentMediaType(kVideo, &actual);
  UINT32 w = 0, h = 0, num = 30, den = 1;
  MFGetAttributeSize(actual.Get(), MF_MT_FRAME_SIZE, &w, &h);
  MFGetAttributeRatio(actual.Get(), MF_MT_FRAME_RATE, &num, &den);
  info_.width = static_cast<int>(w);
  info_.height = static_cast<int>(h);
  info_.fps = static_cast<double>(num) / den;

  PROPVARIANT dur;
  reader_->GetPresentationAttribute(MF_SOURCE_READER_MEDIASOURCE, MF_PD_DURATION, &dur);
  info_.total_frames = static_cast<int64_t>(dur.uhVal.QuadPart * 1e-7 * info_.fps);
  PropVariantClear(&dur);
  gop_frames_ = std::lround(info_.fps);  // assume ~1 s GOP until we observe otherwise
}

bool MFFrameSource::SetPosition(int64_t frame_index) {
  PROPVARIANT pos;
  PropVariantInit(&pos);
  pos.vt = VT_I8;
  pos.hVal.QuadPart = static_cast<LONGLONG>(frame_index / info_.fps * 1e7);  // 100 ns units
  const HRESULT hr = reader_->SetCurrentPosition(GUID_NULL, pos);  // -> keyframe at/before
  PropVariantClear(&pos);
  return SUCCEEDED(hr);
}

bool MFFrameSource::SeekToKeyframeAtOrBefore(int64_t frame_index) {
  just_seeked_ = true;  // next read starts here, not one hop further
  return SetPosition(frame_index);
}

bool MFFrameSource::ReadOne(Frame* out) {
  DWORD flags = 0;
  LONGLONG ts = 0;
  ComPtr<IMFSample> sample;
  if (FAILED(reader_->ReadSample(kVideo, 0, nullptr, &flags, &ts, &sample))) return false;
  if ((flags & MF_SOURCE_READERF_ENDOFSTREAM) || !sample) return false;

  ComPtr<IMFMediaBuffer> buf;
  sample->ConvertToContiguousBuffer(&buf);
  ComPtr<IMF2DBuffer> buf2d;
  buf.As(&buf2d);
  BYTE* scan0 = nullptr;
  LONG pitch = 0;
  // On a DXGI-backed buffer this does a GPU->CPU readback (~2-5 ms at 5.3K). Discrete
  // GPUs don't share memory with the CPU the way Apple silicon does — this copy is the
  // real per-frame cost on Windows, and it's paid only on SAMPLED frames.
  if (FAILED(buf2d->Lock2D(&scan0, &pitch))) return false;

  // Keep the IMF buffer alive (and locked) for as long as anyone holds the Frame.
  struct Owner {
    ComPtr<IMF2DBuffer> b;
    ~Owner() { b->Unlock2D(); }
  };
  auto owner = std::make_shared<Owner>(Owner{buf2d});

  out->width = info_.width;
  out->height = info_.height;
  out->stride = pitch;
  out->bgra = scan0;
  out->index = std::llround(ts * 1e-7 * info_.fps);
  out->owner = owner;
  out->native_handle = nullptr;  // preview path copies into a FlutterDesktopPixelBuffer
  return true;
}

bool MFFrameSource::Next(Frame* out) {
  // Dense mode, or the first read after a seek: plain sequential decode from where we are.
  if (!keyframes_only_ || just_seeked_) {
    just_seeked_ = false;
    if (!ReadOne(out)) return false;
    last_emitted_ = out->index;
    return true;
  }
  // Scan: hop one GOP forward and decode just the keyframe found there. If the hop lands
  // on the keyframe we already emitted (GOP longer than our guess), widen the hop.
  for (int64_t hop = gop_frames_; last_emitted_ + hop < info_.total_frames; hop += gop_frames_) {
    if (!SetPosition(last_emitted_ + hop) || !ReadOne(out)) return false;
    if (out->index > last_emitted_) {
      gop_frames_ = std::max<int64_t>(1, out->index - last_emitted_);
      last_emitted_ = out->index;
      return true;
    }
  }
  return false;
}

}  // namespace sharkeye
