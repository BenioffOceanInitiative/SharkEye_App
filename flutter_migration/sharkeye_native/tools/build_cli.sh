#!/bin/sh
# Builds tools/run_pipeline_cli.mm against the macOS slice of the onnxruntime-c pod.
set -e
cd "$(dirname "$0")/.."
ORT=../app/ios/Pods/onnxruntime-c/onnxruntime.xcframework/macos-arm64_x86_64
mkdir -p build
xcrun clang++ -std=c++17 -O2 -fobjc-arc -arch arm64 -Isrc/include -Idarwin/Classes -F"$ORT" \
  tools/run_pipeline_cli.mm darwin/Classes/AVFrameSource.mm \
  src/keyframe_sampler.cpp src/tracker.cpp src/models.cpp src/pipeline.cpp src/image_util.cpp src/prefetching_frame_source.cpp \
  -framework onnxruntime -framework Foundation -framework AVFoundation -framework CoreMedia \
  -framework CoreVideo -framework VideoToolbox -framework CoreML -framework Network \
  -o build/sharkeye_cli
echo built build/sharkeye_cli
