#include "sharkeye/frame_source_factory.h"

#include "AVFrameSource.h"

namespace sharkeye {
std::unique_ptr<FrameSource> OpenFrameSource(const std::string& path) {
  return std::make_unique<AVFrameSource>(path);
}
}  // namespace sharkeye
