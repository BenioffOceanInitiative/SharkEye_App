// Plain-C++ entry point to the per-platform FrameSource, so Qt/CLI code never includes
// AVFoundation or Media Foundation headers.
#pragma once

#include <memory>
#include <string>

#include "sharkeye/types.h"

namespace sharkeye {

// Opens `path` with the platform decoder (VideoToolbox on Apple, Media Foundation on
// Windows). Throws std::runtime_error if the file can't be opened.
std::unique_ptr<FrameSource> OpenFrameSource(const std::string& path);

}  // namespace sharkeye
