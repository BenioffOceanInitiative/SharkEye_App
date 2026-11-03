# CocoaPods spec shared by iOS and macOS (sharedDarwinSource: true).
Pod::Spec.new do |s|
  s.name             = 'sharkeye_native'
  s.version          = '0.1.0'
  s.summary          = 'SharkEye native inference pipeline'
  s.homepage         = 'https://github.com/BenioffOceanInitiative/SharkEye_App'
  s.license          = { :type => 'Apache-2.0' }
  s.author           = 'BOSL'
  s.source           = { :path => '.' }

  # Apple wrapper + the SAME shared C++ core the Qt app and the Windows build compile
  # (qt_app/core, pulled in via Classes/core/ forwarding files, since CocoaPods won't take
  # sources outside the pod directory).
  s.source_files = 'Classes/**/*.{h,m,mm,swift,cpp}'
  s.public_header_files = 'Classes/SKEngine.h'
  s.pod_target_xcconfig = {
    'CLANG_CXX_LANGUAGE_STANDARD' => 'c++17',
    # Optimize the native pipeline even in Debug builds. At -O0 the per-frame resize/convert
    # loops, SAM preprocessing and mask-length search are several times slower, which makes
    # `flutter run` timings meaningless. (Swift/ObjC glue is unaffected by this setting.)
    'GCC_OPTIMIZATION_LEVEL' => '3',
    'HEADER_SEARCH_PATHS' => '"${PODS_TARGET_SRCROOT}/../core/include" "${PODS_TARGET_SRCROOT}/../core" "${PODS_TARGET_SRCROOT}/../core/platform/apple"',
    'DEFINES_MODULE' => 'YES',
  }

  s.ios.dependency 'Flutter'
  s.osx.dependency 'FlutterMacOS'
  s.ios.deployment_target = '17.0'
  s.osx.deployment_target = '14.0'

  # ONNX Runtime ships an official pod with the CoreML EP built in.
  s.dependency 'onnxruntime-c', '~> 1.30'
  s.frameworks = 'AVFoundation', 'VideoToolbox', 'CoreVideo', 'CoreMedia', 'CoreML'
  s.ios.frameworks = 'BackgroundTasks'
  s.swift_version = '5.9'
end
