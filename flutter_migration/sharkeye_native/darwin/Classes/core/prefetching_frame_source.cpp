// CocoaPods only compiles files inside the pod directory, so each shared-core source is
// forwarded here. The real code lives in qt_app/core/ (reached through the ../core symlink,
// shared with the Qt app and the Windows build).
#include "../../../core/prefetching_frame_source.cpp"
