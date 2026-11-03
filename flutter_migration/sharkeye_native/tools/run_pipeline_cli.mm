// Dev harness: run the shared C++ core + Apple FrameSource on one video from the macOS
// command line (no Flutter), to check parity against the Python pipeline quickly.
//   tools/build_cli.sh && ./build/sharkeye_cli <video> <out_dir> <models_dir> [hfov_degrees]
// hfov_degrees: drone horizontal FOV (73 = Mavic 2 Pro default, 63.5 = Air 2S @ 2688x1512).
#import <Foundation/Foundation.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#import "AVFrameSource.h"
#include "sharkeye/models.h"
#include "sharkeye/pipeline.h"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <video> <out_dir> <models_dir>\n", argv[0]);
    return 2;
  }
  @autoreleasepool {
    const std::string models = argv[3];
    const auto t0 = std::chrono::steady_clock::now();
    sharkeye::YoloDetector det(models + "/yolo.onnx");
    det.WarmUp();
    sharkeye::SamSegmenter sam(models + "/sam_vit_b_encoder.onnx", models + "/sam_vit_b_decoder.onnx");
    sharkeye::Pipeline pipeline(det, sam);
    std::printf("models loaded in %.0f ms\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

    sharkeye::AVFrameSource src(argv[1]);
    const auto info = src.Info();
    std::printf("video %dx%d @ %.2f fps, %lld frames\n", info.width, info.height, info.fps,
                static_cast<long long>(info.total_frames));

    sharkeye::RunRequest req;
    req.video_path = argv[1];
    req.output_dir = argv[2];
    req.drone_name = argc > 4 ? "custom" : "Mavic 2 Pro";
    if (argc > 4) req.fov_radians = std::atof(argv[4]) * M_PI / 180.0;
    req.flight_location = "cli";
    sharkeye::Callbacks cb;
    cb.on_log = [](const std::string& line) { std::printf("%s\n", line.c_str()); };
    const auto r = pipeline.Run(src, req, cb);
    for (const auto& [k, v] : r.timings_ms) std::printf("timing %s: %.0f ms\n", k.c_str(), v);
    for (const auto& t : r.tracks)
      std::printf("track %d: dets=%d best_conf=%.3f avg=%.3f len=%.2f ft significant=%d\n",
                  t.track_id, t.detections, t.best_conf, t.avg_conf, t.length_ft, t.significant);
    std::printf("csv: %s\n", r.csv_path.c_str());
  }
  return 0;
}
