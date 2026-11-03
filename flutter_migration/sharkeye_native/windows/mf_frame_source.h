// SKETCH — Windows implementation of sharkeye::FrameSource using Media Foundation with
// D3D11 hardware decode (the Windows counterpart of darwin/Classes/AVFrameSource.mm).
#pragma once

#include <d3d11.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <wrl/client.h>

#include <string>

#include "sharkeye/types.h"

namespace sharkeye {

class MFFrameSource final : public FrameSource {
 public:
  explicit MFFrameSource(const std::wstring& path);

  VideoInfo Info() const override { return info_; }
  bool SeekToKeyframeAtOrBefore(int64_t frame_index) override;
  void SetKeyframesOnly(bool keyframes_only) override { keyframes_only_ = keyframes_only; }
  bool Next(Frame* out) override;

 private:
  bool ReadOne(Frame* out);
  bool SetPosition(int64_t frame_index);

  Microsoft::WRL::ComPtr<ID3D11Device> device_;
  Microsoft::WRL::ComPtr<IMFDXGIDeviceManager> dxgi_manager_;
  Microsoft::WRL::ComPtr<IMFSourceReader> reader_;
  VideoInfo info_;
  bool keyframes_only_ = true;
  int64_t last_emitted_ = -1;
  bool just_seeked_ = true;
  int64_t gop_frames_ = 30;  // updated from observed keyframe spacing
};

}  // namespace sharkeye
