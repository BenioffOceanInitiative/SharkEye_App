#include "sharkeye/image_util.h"

#include <algorithm>
#include <cmath>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb_image_write.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "third_party/stb_image_resize2.h"

namespace sharkeye {

Image ResizeBgra(const Frame& f, int out_w, int out_h) {
  Image out{out_w, out_h, 4, std::vector<uint8_t>(static_cast<size_t>(out_w) * out_h * 4)};
  stbir_resize(f.bgra, f.width, f.height, f.stride, out.data.data(), out_w, out_h, out_w * 4,
               STBIR_BGRA, STBIR_TYPE_UINT8, STBIR_EDGE_CLAMP, STBIR_FILTER_TRIANGLE);
  return out;
}

Image BgraToRgb(const uint8_t* bgra, int w, int h, int stride) {
  Image out{w, h, 3, std::vector<uint8_t>(static_cast<size_t>(w) * h * 3)};
  for (int y = 0; y < h; ++y) {
    const uint8_t* s = bgra + static_cast<size_t>(y) * stride;
    uint8_t* d = out.data.data() + static_cast<size_t>(y) * w * 3;
    for (int x = 0; x < w; ++x) {
      d[3 * x + 0] = s[4 * x + 2];
      d[3 * x + 1] = s[4 * x + 1];
      d[3 * x + 2] = s[4 * x + 0];
    }
  }
  return out;
}

bool WriteJpeg(const std::string& path, const Image& rgb, int quality) {
  return stbi_write_jpg(path.c_str(), rgb.width, rgb.height, rgb.channels, rgb.data.data(),
                        quality) != 0;
}

void DrawRect(Image& img, int x1, int y1, int x2, int y2, uint8_t r, uint8_t g, uint8_t b,
              int thickness) {
  auto put = [&](int x, int y) {
    if (x < 0 || y < 0 || x >= img.width || y >= img.height) return;
    uint8_t* p = img.data.data() + (static_cast<size_t>(y) * img.width + x) * img.channels;
    p[0] = r; p[1] = g; p[2] = b;
  };
  for (int t = 0; t < thickness; ++t) {
    for (int x = x1; x <= x2; ++x) { put(x, y1 + t); put(x, y2 - t); }
    for (int y = y1; y <= y2; ++y) { put(x1 + t, y); put(x2 - t, y); }
  }
}

void BlendMask(Image& img, const std::vector<uint8_t>& mask, uint8_t r, uint8_t g, uint8_t b,
               float alpha) {
  const uint8_t c[3] = {r, g, b};
  for (size_t i = 0; i < mask.size(); ++i) {
    if (!mask[i]) continue;
    uint8_t* p = img.data.data() + i * img.channels;
    for (int k = 0; k < 3; ++k) p[k] = static_cast<uint8_t>(p[k] * (1 - alpha) + c[k] * alpha);
  }
}

MaskBox FindMaskBox(const std::vector<uint8_t>& mask, int w, int h) {
  MaskBox box{w, h, 0, 0};
  for (int y = 0; y < h; ++y) {
    const uint8_t* row = mask.data() + static_cast<size_t>(y) * w;
    for (int x = 0; x < w; ++x) {
      if (!row[x]) continue;
      box.x0 = std::min(box.x0, x);
      box.x1 = std::max(box.x1, x + 1);
      box.y0 = std::min(box.y0, y);
      box.y1 = y + 1;
    }
  }
  return box;
}

Image CopyRect(const Image& img, const MaskBox& box) {
  Image patch{box.width(), box.height(), img.channels,
              std::vector<uint8_t>(static_cast<size_t>(box.width()) * box.height() * img.channels)};
  const size_t row_bytes = static_cast<size_t>(box.width()) * img.channels;
  for (int y = 0; y < box.height(); ++y) {
    const size_t src = (static_cast<size_t>(y + box.y0) * img.width + box.x0) * img.channels;
    std::copy_n(img.data.data() + src, row_bytes, patch.data.data() + y * row_bytes);
  }
  return patch;
}

void PasteRect(Image& img, const Image& patch, const MaskBox& box) {
  const size_t row_bytes = static_cast<size_t>(box.width()) * img.channels;
  for (int y = 0; y < box.height(); ++y) {
    const size_t dst = (static_cast<size_t>(y + box.y0) * img.width + box.x0) * img.channels;
    std::copy_n(patch.data.data() + y * row_bytes, row_bytes, img.data.data() + dst);
  }
}

double FindPixelLength(const std::vector<uint8_t>& mask, int w, int h) {
  // Everything below works inside the mask's bounding box, so a small shark in a 5.3K frame
  // doesn't need a 64 MB label buffer. Coordinates are box-relative; only distances are used.
  const MaskBox box = FindMaskBox(mask, w, h);
  if (box.empty()) return 0;
  const int rw = box.width(), rh = box.height();
  const auto set = [&](int x, int y) {
    return mask[static_cast<size_t>(y + box.y0) * w + x + box.x0] != 0;
  };

  // 1. Largest 8-connected component (scipy.ndimage.label equivalent), iterative flood fill.
  std::vector<int> label(static_cast<size_t>(rw) * rh, 0);
  std::vector<int> stack;
  int best_label = 0, best_size = 0, next = 0;
  for (int start = 0; start < static_cast<int>(label.size()); ++start) {
    if (!set(start % rw, start / rw) || label[start]) continue;
    const int id = ++next;
    int size = 0;
    stack.push_back(start);
    label[start] = id;
    while (!stack.empty()) {
      const int p = stack.back();
      stack.pop_back();
      ++size;
      const int px = p % rw, py = p / rw;
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          const int nx = px + dx, ny = py + dy;
          if (nx < 0 || ny < 0 || nx >= rw || ny >= rh) continue;
          const int q = ny * rw + nx;
          if (set(nx, ny) && !label[q]) { label[q] = id; stack.push_back(q); }
        }
    }
    if (size > best_size) { best_size = size; best_label = id; }
  }
  if (!best_label) return 0;

  // 2. Convex hull (Andrew's monotone chain) of the component's pixel coordinates. Only the
  //    leftmost/rightmost pixel of each row can be on the hull, which keeps this cheap.
  struct P { long long x, y; };
  std::vector<P> pts;
  for (int y = 0; y < rh; ++y) {
    int lo = -1, hi = -1;
    for (int x = 0; x < rw; ++x)
      if (label[y * rw + x] == best_label) { if (lo < 0) lo = x; hi = x; }
    if (lo >= 0) { pts.push_back({lo, y}); if (hi != lo) pts.push_back({hi, y}); }
  }
  std::sort(pts.begin(), pts.end(), [](P a, P b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
  auto cross = [](P o, P a, P b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); };
  std::vector<P> hull(2 * pts.size());
  size_t k = 0;
  for (size_t i = 0; i < pts.size(); ++i) {
    while (k >= 2 && cross(hull[k - 2], hull[k - 1], pts[i]) <= 0) --k;
    hull[k++] = pts[i];
  }
  for (size_t i = pts.size() - 1, t = k + 1; i-- > 0;) {
    while (k >= t && cross(hull[k - 2], hull[k - 1], pts[i]) <= 0) --k;
    hull[k++] = pts[i];
  }
  hull.resize(k > 1 ? k - 1 : k);

  // 3. Diameter: max pairwise distance between hull vertices.
  double best = 0;
  for (size_t i = 0; i < hull.size(); ++i)
    for (size_t j = i + 1; j < hull.size(); ++j)
      best = std::max(best, std::hypot(double(hull[i].x - hull[j].x), double(hull[i].y - hull[j].y)));
  return best;
}

}  // namespace sharkeye
