# SKETCH — Windows plugin build. Pulls in the SAME shared core as the Apple podspec.
cmake_minimum_required(VERSION 3.20)
set(PROJECT_NAME "sharkeye_native")
project(${PROJECT_NAME} LANGUAGES CXX)
set(PLUGIN_NAME "sharkeye_native_plugin")

# The shared core lives in qt_app/core (see qt_app/CMakeLists.txt for its sources).
set(SHARKEYE_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../core")  # symlink -> ../../qt_app/core
add_library(sharkeye_core STATIC
  ${SHARKEYE_CORE_DIR}/keyframe_sampler.cpp ${SHARKEYE_CORE_DIR}/tracker.cpp ${SHARKEYE_CORE_DIR}/models.cpp
  ${SHARKEYE_CORE_DIR}/pipeline.cpp ${SHARKEYE_CORE_DIR}/image_util.cpp
  ${SHARKEYE_CORE_DIR}/prefetching_frame_source.cpp ${SHARKEYE_CORE_DIR}/clip_history.cpp
  ${SHARKEYE_CORE_DIR}/platform/windows/mf_frame_source.cpp ${SHARKEYE_CORE_DIR}/platform/windows/frame_source_factory.cpp)
target_include_directories(sharkeye_core PUBLIC ${SHARKEYE_CORE_DIR}/include ${SHARKEYE_CORE_DIR} ${SHARKEYE_CORE_DIR}/platform/windows "${ONNXRUNTIME_DIR}/include")
target_link_libraries(sharkeye_core PUBLIC "${ONNXRUNTIME_DIR}/lib/onnxruntime.lib" mfplat mfreadwrite mfuuid d3d11 dxgi)
target_compile_definitions(sharkeye_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)

add_library(${PLUGIN_NAME} SHARED
  sharkeye_native_plugin.cpp
  mf_frame_source.cpp
  messages.g.cpp
)
apply_standard_settings(${PLUGIN_NAME})
set_target_properties(${PLUGIN_NAME} PROPERTIES CXX_VISIBILITY_PRESET hidden)
target_compile_definitions(${PLUGIN_NAME} PRIVATE FLUTTER_PLUGIN_IMPL)
target_include_directories(${PLUGIN_NAME} INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(${PLUGIN_NAME} PRIVATE flutter flutter_wrapper_plugin sharkeye_core
  mfplat mfreadwrite mfuuid d3d11)

# Ship ONNX Runtime (DirectML build) + DirectML.dll + OpenCV next to the .exe.
set(sharkeye_native_bundled_libraries
  "${ONNXRUNTIME_DIR}/lib/onnxruntime.dll"
  "${ONNXRUNTIME_DIR}/lib/DirectML.dll"
  PARENT_SCOPE
)
