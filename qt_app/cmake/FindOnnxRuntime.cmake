# Locates ONNX Runtime and defines the imported target onnxruntime::onnxruntime.
#
#   -DONNXRUNTIME_DIR=<dir>
#     Apple:   a directory containing onnxruntime.framework (an xcframework slice), or the
#              xcframework root (the matching slice is picked for macOS / iOS / simulator).
#     Windows: an onnxruntime-win-x64-* release dir (include/ + lib/). Use the DirectML
#              build (Microsoft.ML.OnnxRuntime.DirectML) so the DML execution provider exists.
#
# Default on Apple: the CocoaPods xcframework already vendored by flutter_migration/, so a
# dev build needs no extra download. CI fetches a release build into ONNXRUNTIME_DIR instead.
if(TARGET onnxruntime::onnxruntime)
  return()
endif()

set(ONNXRUNTIME_DIR "" CACHE PATH "ONNX Runtime location (see cmake/FindOnnxRuntime.cmake)")

if(APPLE)
  set(_ort_root "${ONNXRUNTIME_DIR}")
  if(_ort_root STREQUAL "")
    set(_ort_root "${CMAKE_CURRENT_LIST_DIR}/../../flutter_migration/app/ios/Pods/onnxruntime-c/onnxruntime.xcframework")
  endif()
  if(EXISTS "${_ort_root}/onnxruntime.framework")
    set(_ort_fw_dir "${_ort_root}")
  else()
    if(IOS)
      if(CMAKE_OSX_SYSROOT MATCHES "Simulator")
        set(_slice ios-arm64_x86_64-simulator)
      else()
        set(_slice ios-arm64)
      endif()
    else()
      set(_slice macos-arm64_x86_64)
    endif()
    set(_ort_fw_dir "${_ort_root}/${_slice}")
  endif()
  if(NOT EXISTS "${_ort_fw_dir}/onnxruntime.framework")
    message(FATAL_ERROR "onnxruntime.framework not found under ${_ort_fw_dir}. Set -DONNXRUNTIME_DIR.")
  endif()
  add_library(onnxruntime::onnxruntime INTERFACE IMPORTED)
  set_target_properties(onnxruntime::onnxruntime PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${_ort_fw_dir}/onnxruntime.framework/Headers"
    INTERFACE_LINK_OPTIONS "-F${_ort_fw_dir}"
    INTERFACE_LINK_LIBRARIES "-framework onnxruntime")
  set(ONNXRUNTIME_FRAMEWORK_DIR "${_ort_fw_dir}" CACHE INTERNAL "")
  message(STATUS "ONNX Runtime: ${_ort_fw_dir}/onnxruntime.framework")
elseif(WIN32)
  if(ONNXRUNTIME_DIR STREQUAL "" OR NOT EXISTS "${ONNXRUNTIME_DIR}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "Set -DONNXRUNTIME_DIR to an onnxruntime-win-x64 (DirectML) release directory.")
  endif()
  add_library(onnxruntime::onnxruntime SHARED IMPORTED)
  set_target_properties(onnxruntime::onnxruntime PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_DIR}/include"
    IMPORTED_IMPLIB "${ONNXRUNTIME_DIR}/lib/onnxruntime.lib"
    IMPORTED_LOCATION "${ONNXRUNTIME_DIR}/lib/onnxruntime.dll")
  set(ONNXRUNTIME_RUNTIME_DLLS "${ONNXRUNTIME_DIR}/lib/onnxruntime.dll;${ONNXRUNTIME_DIR}/lib/DirectML.dll" CACHE INTERNAL "")
  message(STATUS "ONNX Runtime: ${ONNXRUNTIME_DIR}")
else()
  message(FATAL_ERROR "Unsupported platform for SharkEye Qt (macOS, iPadOS, Windows only).")
endif()
