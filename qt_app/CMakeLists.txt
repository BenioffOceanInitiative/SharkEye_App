cmake_minimum_required(VERSION 3.21)
project(SharkEyeQt VERSION 0.1.0 LANGUAGES C CXX)
if(APPLE)
  enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(APPLE AND NOT IOS AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET 14.4)
endif()

option(SHARKEYE_BUILD_CLI "Build the parity CLI (no Qt)" ON)
option(SHARKEYE_BUILD_APP "Build the Qt Quick application" ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FindOnnxRuntime)

# ---------------------------------------------------------------- core (no Qt)
add_library(sharkeye_core STATIC
  core/keyframe_sampler.cpp
  core/tracker.cpp
  core/models.cpp
  core/pipeline.cpp
  core/image_util.cpp
  core/prefetching_frame_source.cpp
  core/clip_history.cpp
)
target_include_directories(sharkeye_core PUBLIC core/include core)
target_link_libraries(sharkeye_core PUBLIC onnxruntime::onnxruntime)
if(APPLE)
  target_sources(sharkeye_core PRIVATE core/platform/apple/AVFrameSource.mm core/platform/apple/frame_source_factory.mm)
  target_include_directories(sharkeye_core PRIVATE core/platform/apple)
  target_compile_options(sharkeye_core PRIVATE -fobjc-arc)
  target_link_libraries(sharkeye_core PUBLIC
    "-framework Foundation" "-framework AVFoundation" "-framework CoreMedia"
    "-framework CoreVideo" "-framework VideoToolbox" "-framework CoreML" "-framework Network")
elseif(WIN32)
  target_sources(sharkeye_core PRIVATE core/platform/windows/mf_frame_source.cpp core/platform/windows/frame_source_factory.cpp)
  target_include_directories(sharkeye_core PRIVATE core/platform/windows)
  target_link_libraries(sharkeye_core PUBLIC mfplat mfreadwrite mfuuid d3d11 dxgi)
  target_compile_definitions(sharkeye_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# ---------------------------------------------------------------- parity CLI
if(SHARKEYE_BUILD_CLI)
  add_executable(sharkeye_cli cli/main.cpp)
  target_link_libraries(sharkeye_cli PRIVATE sharkeye_core)
  if(APPLE)
    set_target_properties(sharkeye_cli PROPERTIES BUILD_RPATH "${ONNXRUNTIME_FRAMEWORK_DIR}")
  endif()
endif()

# ---------------------------------------------------------------- Qt app
if(SHARKEYE_BUILD_APP)
  find_package(Qt6 6.5 REQUIRED COMPONENTS Core Gui Qml Quick QuickControls2 Network Svg Concurrent)
  qt_standard_project_setup(REQUIRES 6.5)
  qt_policy(SET QTP0001 NEW)

  # miniz: zip writer for cloud upload (public domain / MIT).
  add_library(miniz STATIC third_party/miniz/miniz.c)
  target_include_directories(miniz PUBLIC third_party/miniz)
  target_compile_definitions(miniz PUBLIC MINIZ_NO_ZLIB_COMPATIBLE_NAMES)

  qt_add_executable(SharkEye
    app/main.cpp
    app/AppSettings.h app/AppSettings.cpp
    app/Engine.h app/Engine.cpp
    app/ProcessingController.h app/ProcessingController.cpp
    app/ResultsStore.h app/ResultsStore.cpp
    app/Uploader.h app/Uploader.cpp
    app/ImagePainter.h app/ImagePainter.cpp
    app/ClipPlayer.h app/ClipPlayer.cpp
    app/Paths.h app/Paths.cpp
  )
  file(GLOB SHARKEYE_QML_ABS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/qml/*.qml")
  set(SHARKEYE_QML "")
  foreach(f ${SHARKEYE_QML_ABS})
    file(RELATIVE_PATH rel "${CMAKE_CURRENT_SOURCE_DIR}" "${f}")
    list(APPEND SHARKEYE_QML "${rel}")
  endforeach()
  set_source_files_properties(qml/Theme.qml PROPERTIES QT_QML_SINGLETON_TYPE TRUE)
  file(GLOB SHARKEYE_IMAGES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../assets/images/*")
  foreach(img ${SHARKEYE_IMAGES})
    get_filename_component(name "${img}" NAME)
    set_source_files_properties("${img}" PROPERTIES QT_RESOURCE_ALIAS "images/${name}")
  endforeach()
  # QML files live at qrc:/qt/qml/SharkEye/qml/*.qml (module import "SharkEye"); images are
  # added as a plain resource at qrc:/images/<name>.
  qt_add_qml_module(SharkEye
    URI SharkEye
    VERSION 1.0
    QML_FILES ${SHARKEYE_QML}
  )
  qt_add_resources(SharkEye "images" PREFIX "/" FILES ${SHARKEYE_IMAGES})
  target_include_directories(SharkEye PRIVATE app)
  target_link_libraries(SharkEye PRIVATE sharkeye_core miniz
    Qt6::Core Qt6::Gui Qt6::Qml Qt6::Quick Qt6::QuickControls2 Qt6::Network Qt6::Svg Qt6::Concurrent)
  set_target_properties(SharkEye PROPERTIES
    WIN32_EXECUTABLE TRUE
    MACOSX_BUNDLE TRUE
    MACOSX_BUNDLE_GUI_IDENTIFIER edu.ucsb.bosl.sharkeye
    MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION}
    MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION})
  if(APPLE)
    set_target_properties(SharkEye PROPERTIES BUILD_RPATH "${ONNXRUNTIME_FRAMEWORK_DIR}")
    if(IOS)
      set_target_properties(SharkEye PROPERTIES
        XCODE_ATTRIBUTE_TARGETED_DEVICE_FAMILY "2"   # iPad only
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/platform/ios/Info.plist")
    else()
      # The CocoaPods onnxruntime.framework is a static framework (prelinked objects), so
      # nothing needs bundling. A dynamic ORT release would go in Contents/Frameworks.
      set_target_properties(SharkEye PROPERTIES INSTALL_RPATH "@executable_path/../Frameworks")
    endif()
  elseif(WIN32)
    add_custom_command(TARGET SharkEye POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ONNXRUNTIME_RUNTIME_DLLS} $<TARGET_FILE_DIR:SharkEye>)
  endif()
endif()
