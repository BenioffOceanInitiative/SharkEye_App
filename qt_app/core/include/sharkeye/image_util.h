// Small, dependency-free image helpers for the shared core (replaces OpenCV, which would
// add ~100+ MB to the iPad app for the five operations below). Backed by stb (public
// domain, single-header) in third_party/.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "sharkeye/types.h"

namespace sharkeye {

// Tightly packed 8-bit image (no row padding).
struct Image {
  int width = 0, height = 0, channels = 0;
  std::vector<uint8_t> data;
};

// Resize a BGRA frame (triangle filter, like cv2 INTER_LINEAR/AREA for our purposes).
Image ResizeBgra(const Frame& f, int out_w, int out_h);

// BGRA (strided) -> packed RGB.
Image BgraToRgb(const uint8_t* bgra, int w, int h, int stride);
inline Image BgraToRgb(const Frame& f) { return BgraToRgb(f.bgra, f.width, f.height, f.stride); }

bool WriteJpeg(const std::string& path, const Image& rgb, int quality = 90);

// In-place drawing on a packed RGB image.
void DrawRect(Image& rgb, int x1, int y1, int x2, int y2, uint8_t r, uint8_t g, uint8_t b,
              int thickness);
// Alpha-blend `color` into pixels where mask != 0.
void BlendMask(Image& rgb, const std::vector<uint8_t>& mask, uint8_t r, uint8_t g, uint8_t b,
               float alpha);

// Port of segmentation_model.find_pixel_length: largest 8-connected region -> convex hull
// -> max pairwise distance between hull points.
double FindPixelLength(const std::vector<uint8_t>& mask, int width, int height);

}  // namespace sharkeye
