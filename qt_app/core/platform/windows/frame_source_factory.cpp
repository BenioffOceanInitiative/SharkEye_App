#include "sharkeye/frame_source_factory.h"

#include "mf_frame_source.h"

namespace sharkeye {
std::unique_ptr<FrameSource> OpenFrameSource(const std::string& path) {
  return std::make_unique<MFFrameSource>(path);
}
}  // namespace sharkeye
