#include "hx_pool.h"
#include "depth_estimation_ros2/f7_pipeline.hpp"

#include <thread>
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "depth_estimation_ros2/band_stop.h"
#include "depth_estimation_ros2/direct_map.hpp"
#include "depth_estimation_ros2/direct_stages.h"
#include "depth_estimation_ros2/pair_align.h"
#include "depth_estimation_ros2/engine_ops.hpp"
#include "depth_estimation_ros2/fine_refine.h"
#include "depth_estimation_ros2/fine_refine256.h"
#include "depth_estimation_ros2/fisheye_pieces.h"
#include "depth_estimation_ros2/second_look.h"
#include "depth_estimation_ros2/side_choice.h"
#include "depth_estimation_ros2/sph_fused.h"
#include "depth_estimation_ros2/stem_kernel.h"

namespace depth_estimation {

// ================================================================================================= PiecePreprocessor ==
PiecePreprocessor::PiecePreprocessor(const RigCalib& rig, const std::array<cv::Mat, 4>& keep) {
  const int PH = f7::kPieceH, PW = f7::kPieceW;
  for (int k = 0; k < 4; ++k) {
    const CameraCalib& c = rig.cam[k];
    Cam& cam = cams_[k];
    cam.width = c.width;
    cam.height = c.height;
    const uint8_t* kp = nullptr;
    cv::Mat keep_c;
    if (!keep[k].empty()) {
      if (keep[k].cols != c.width || keep[k].rows != c.height || keep[k].type() != CV_8UC1)
        throw std::runtime_error("body mask of camera " + std::to_string(k) + " must be 8-bit, " + std::to_string(c.width) + " x " +
                                 std::to_string(c.height));
      keep_c = keep[k].isContinuous() ? keep[k] : keep[k].clone();
      kp = keep_c.data;
    }
    const PieceTable t = BuildPieceTable(c, kp);
    // the part of the fisheye image the valid piece pixels read (+ the bilinear neighbour and the blur's support)
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    size_t nvalid = 0;
    for (size_t i = 0; i < t.ok.size(); ++i) {
      if (!t.ok[i]) continue;
      ++nvalid;
      x0 = std::min(x0, t.map_x[i]); x1 = std::max(x1, t.map_x[i]);
      y0 = std::min(y0, t.map_y[i]); y1 = std::max(y1, t.map_y[i]);
    }
    cam.valid_fraction = static_cast<double>(nvalid) / t.ok.size();
    if (nvalid == 0) throw std::runtime_error("camera " + std::to_string(k) + ": no valid piece pixel (check the calibration)");
    const int rx0 = std::max(0, static_cast<int>(std::floor(x0)) - 1), ry0 = std::max(0, static_cast<int>(std::floor(y0)) - 1);
    const int rx1 = std::min(c.width, static_cast<int>(std::ceil(x1)) + 3), ry1 = std::min(c.height, static_cast<int>(std::ceil(y1)) + 3);
    cam.roi = cv::Rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
    cv::Mat mx(PH, PW, CV_32FC1), my(PH, PW, CV_32FC1);
    cam.mask = cv::Mat(PH, PW, CV_8UC4);
    for (int i = 0; i < PH; ++i) {
      float* px = mx.ptr<float>(i);
      float* py = my.ptr<float>(i);
      uint32_t* pm = cam.mask.ptr<uint32_t>(i);
      for (int j = 0; j < PW; ++j) {
        const size_t idx = static_cast<size_t>(i) * PW + j;
        const bool ok = t.ok[idx] != 0;
        // invalid pixels read far outside the image (constant border), so they never touch pixels outside the blurred part
        px[j] = ok ? t.map_x[idx] - rx0 : -100.f;
        py[j] = ok ? t.map_y[idx] - ry0 : -100.f;
        pm[j] = ok ? 0xFFFFFFFFu : 0u;
      }
    }
    cv::convertMaps(mx, my, cam.map1, cam.map2, CV_16SC2, false);
  }
}

void PiecePreprocessor::Run(int k, const cv::Mat& image, Encoding enc, uint8_t* dst_rgba, double* step_ms) {
  Cam& cam = cams_[k];
  if (image.cols != cam.width || image.rows != cam.height)
    throw std::runtime_error("camera " + std::to_string(k) + ": image is " + std::to_string(image.cols) + " x " + std::to_string(image.rows) +
                             ", the calibration says " + std::to_string(cam.width) + " x " + std::to_string(cam.height));
  const int need = enc == Encoding::kMono ? CV_8UC1 : CV_8UC3;
  if (image.type() != need) throw std::runtime_error("camera " + std::to_string(k) + ": unexpected image type");
  // Gaussian pre-blur (anti-aliasing of the 4.4 px/deg resampling) of the part that is read; the filter takes its border pixels
  // from the surrounding image, so the result equals blurring the whole image
  using C = std::chrono::steady_clock;
  auto t = C::now();
  auto lap = [&](int i) {
    if (!step_ms) return;
    const auto n = C::now();
    step_ms[i] = std::chrono::duration<double, std::milli>(n - t).count();
    t = n;
  };
  cv::GaussianBlur(image(cam.roi), cam.blurred, cv::Size(0, 0), f7::kPieceBlurSigma);
  lap(0);
  cv::remap(cam.blurred, cam.piece, cam.map1, cam.map2, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar());
  lap(1);
  cv::Mat dst(f7::kPieceH, f7::kPieceW, CV_8UC4, dst_rgba);
  cv::cvtColor(cam.piece, dst, enc == Encoding::kBgr ? cv::COLOR_BGR2RGBA : enc == Encoding::kRgb ? cv::COLOR_RGB2RGBA : cv::COLOR_GRAY2RGBA);
  lap(2);
  cv::bitwise_and(dst, cam.mask, dst);
  lap(3);
}

// ========================================================================================== camera images for the GPU ==
namespace {
// IN bytes per pixel in the source with blue at B (3: colour; 1: grey, B = 0), OUT bytes per pixel in the result. 16 pixels at a time with
// OpenCV's vector types (SSE, NEON), the rest of the row one by one
template <int IN, int B, int OUT>
void PackRow(const uint8_t* s, uint8_t* d, int W) {
  constexpr int G = IN == 3 ? 1 : 0, R = IN == 3 ? 2 - B : 0;
  int x = 0;
#if CV_SIMD128
  const cv::v_uint8x16 full = cv::v_setall_u8(255);
  for (; x + 16 <= W; x += 16) {
    cv::v_uint8x16 c[3];
    if (IN == 3) cv::v_load_deinterleave(s + 3 * x, c[0], c[1], c[2]);
    else c[0] = cv::v_load(s + x);
    if (OUT == 4) cv::v_store_interleave(d + 4 * x, c[B], c[G], c[R], full);
    else cv::v_store_interleave(d + 3 * x, c[B], c[G], c[R]);
  }
#endif
  for (; x < W; ++x) {
    d[OUT * x] = s[IN * x + B];
    d[OUT * x + 1] = s[IN * x + G];
    d[OUT * x + 2] = s[IN * x + R];
    if (OUT == 4) d[OUT * x + 3] = 255;
  }
}
}  // namespace

void PackImage(const cv::Mat& image, PiecePreprocessor::Encoding enc, int channels, uint8_t* dst) {
  using E = PiecePreprocessor::Encoding;
  if (image.type() != (enc == E::kMono ? CV_8UC1 : CV_8UC3) || (channels != 3 && channels != 4)) throw std::runtime_error("PackImage: unexpected image type");
  const bool a = channels == 4;
  auto row = enc == E::kBgr ? (a ? PackRow<3, 0, 4> : PackRow<3, 0, 3>) : enc == E::kRgb ? (a ? PackRow<3, 2, 4> : PackRow<3, 2, 3>) : (a ? PackRow<1, 0, 4> : PackRow<1, 0, 3>);
  for (int y = 0; y < image.rows; ++y) row(image.ptr<uint8_t>(y), dst + static_cast<size_t>(y) * image.cols * channels, image.cols);
}

std::string IncompleteImage(const uint8_t* d, size_t n) {
  if (n == 0) return "the compressed image is empty";
  static const uint8_t kPng[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
  const char* const cut = "the compressed image is cut off (it has no end marker)";
  if (n >= 2 && d[0] == 0xFF && d[1] == 0xD8) {                               // JPEG: from the back, the end marker has to come before a start of picture data
    for (size_t i = n - 1; i-- > 0;)
      if (d[i] == 0xFF && (d[i + 1] == 0xD9 || d[i + 1] == 0xDA)) return d[i + 1] == 0xD9 ? "" : cut;
    return cut;
  }
  if (n >= 8 && std::memcmp(d, kPng, 8) == 0) {                              // PNG: the chunk IEND closes it
    for (size_t i = n >= 8 ? n - 7 : 0; i-- > 8;)
      if (std::memcmp(d + i, "IEND", 4) == 0) return "";
    return cut;
  }
  return "";                                                                 // another format: the decoder decides
}

std::string DecodeImage(const uint8_t* data, size_t bytes, int W, int H, int channels, cv::Mat* scratch, uint8_t* dst) {
  const std::string incomplete = IncompleteImage(data, bytes);
  if (!incomplete.empty()) return incomplete;
  if (channels == 4) scratch->create(H, W, CV_8UC3);                          // new memory for the first image only
  uint8_t* const to = channels == 4 ? scratch->data : dst;
  // cv::imdecode does not touch the image it is given when it finds no picture in the data, and reports nothing: without this mark in its
  // first pixels, the picture of an earlier set would pass as the new one
  uint8_t mark[48];
  for (int i = 0; i < 48; ++i) mark[i] = static_cast<uint8_t>(i * 197 + 91);
  std::memcpy(to, mark, sizeof mark);
  cv::Mat out(H, W, CV_8UC3, to);
  cv::imdecode(cv::Mat(1, static_cast<int>(bytes), CV_8UC1, const_cast<uint8_t*>(data)), cv::IMREAD_COLOR, &out);
  if (out.empty() || (out.data == to && std::memcmp(to, mark, sizeof mark) == 0)) return "cannot decode the compressed image";
  if (out.data != to)                                                         // another size: OpenCV has made an image of its own
    return "image is " + std::to_string(out.cols) + " x " + std::to_string(out.rows) + ", the calibration says " + std::to_string(W) + " x " + std::to_string(H);
  if (channels == 4) PackImage(out, PiecePreprocessor::Encoding::kBgr, 4, dst);
  return "";
}

std::string DecodeImageFast(FastJpeg* jpeg, const FastJpeg::Helper& helper, const uint8_t* data, size_t bytes, int W, int H, cv::Mat* scratch, uint8_t* dst) {
  if (jpeg->Decode(data, bytes, W, H, dst, static_cast<size_t>(W) * 4, helper)) return "";
  return DecodeImage(data, bytes, W, H, 4, scratch, dst);                      // another form, or damage: as always
}

std::string CheckFastJpeg(int W, int H, const std::vector<std::vector<uint8_t>>& parts) {
  cv::Mat picture(H, W, CV_8UC3);                                              // smooth colours, hard edges, noise: all ranges of brightness and colour
  uint32_t seed = 1;
  for (int y = 0; y < H; ++y) {
    uint8_t* p = picture.ptr<uint8_t>(y);
    for (int x = 0; x < W; ++x) {
      seed = seed * 1664525u + 1013904223u;
      const int noise = static_cast<int>(seed >> 27) - 16, edge = ((x / 40 + y / 56) % 3) * 70;
      p[3 * x] = cv::saturate_cast<uint8_t>(x * 255 / W + noise);
      p[3 * x + 1] = cv::saturate_cast<uint8_t>(edge + y * 120 / H + noise);
      p[3 * x + 2] = cv::saturate_cast<uint8_t>(255 - (x + y) * 255 / (W + H) + 2 * noise);
    }
  }
  std::vector<uint8_t> file;
  const size_t bytes = static_cast<size_t>(W) * H * 4;
  std::vector<uint8_t> a(bytes), b(bytes, 1);
  cv::Mat scratch;
  FastJpeg jpeg;
  for (const int quality : {90, 75}) {
    if (!cv::imencode(".jpg", picture, file, {cv::IMWRITE_JPEG_QUALITY, quality})) return "OpenCV cannot write a JPEG";
    const std::string wrong = DecodeImage(file.data(), file.size(), W, H, 4, &scratch, a.data());
    if (!wrong.empty()) return "OpenCV: " + wrong;
    if (!jpeg.Decode(file.data(), file.size(), W, H, b.data(), static_cast<size_t>(W) * 4)) return jpeg.why();
    if (a != b) return "OpenCV's JPEG library rounds in another way here";
    for (const std::vector<uint8_t>& part : parts) {                           // the wanted blocks as in the whole picture, the others untouched
      FastJpeg some;
      some.Only(W, H, part);
      std::fill(b.begin(), b.end(), 1);                                        // (no pixel is like this: alpha is 255)
      if (!some.Decode(file.data(), file.size(), W, H, b.data(), static_cast<size_t>(W) * 4)) return some.why();
      for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; x += 16) {
          const size_t at = (static_cast<size_t>(y) * W + x) * 4;
          if (part[static_cast<size_t>(y / 16) * (W / 16) + x / 16] ? std::memcmp(&a[at], &b[at], 64) != 0 : b[at + 3] != 1 || b[at + 63] != 1) return "a part of a picture is not like the whole";
        }
    }
  }
  return "";
}

// ======================================================================================================== F7Pipeline ==
namespace {

class TrtLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << msg << std::endl;
  }
};

struct GridCfg {
  int PH, PW, H, WIN, RH, RW, RHF;
  double pxr, rpxr, rpxr_a, rpxr_f, K;
};

int R8(double x) { return static_cast<int>(std::ceil(std::round(x * 1e6) / 1e6 / 8.0) * 8); }

// The grid of the network at `scale` x 2.2 px/deg (1 = output grid, 2 = input grid), body-fixed view B224.
GridCfg MakeGrid(int scale, double hx = 1.0, int grid_w = 0, int grid_h = 0) {
  GridCfg g{};
  const double pxd = f7::kPxd * scale, rad = 180.0 / f7::kPi;
  g.pxr = pxd * rad;
  g.PH = R8(120 * pxd); g.PW = R8(208 * pxd);
  g.H = g.PH; g.WIN = g.PH;
  g.K = f7::kK * scale;
  g.RW = (grid_w > 0 ? grid_w : f7::kGridW) * scale; g.RH = (grid_h > 0 ? grid_h : f7::kGridH) * scale;
  g.rpxr = g.pxr * hx;                                   // round 36: the columns may be finer than the rows and the windows
  const double pxd_a = f7::kPxdRows * scale * (g.RH / static_cast<double>(f7::kGridH * scale));   // round 38: more rows over the same view
  g.rpxr_a = pxd_a * rad;
  g.RHF = static_cast<int>(std::lround(g.RH * pxd / pxd_a));
  g.rpxr_f = g.rpxr_a * g.RHF / g.RH;
  if (std::fabs(g.rpxr_f - g.rpxr) <= 1e-9 * g.rpxr) g.rpxr_f = g.rpxr;
  return g;
}

void Check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void SphCheck(int ret, const char* what) {
  if (ret != 0) throw std::runtime_error(std::string(what) + ": " + sph_last_error());
}
void SkCheck(int ret) { if (ret != 0) throw std::runtime_error(std::string("stem kernels: ") + sk_last_error()); }
void SlCheck(int ret) { if (ret != 0) throw std::runtime_error(std::string("second look: ") + sl_last_error()); }

using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

}  // namespace

namespace {
// An engine without the stem starts from two tensors that the package's stem kernels compute. They are called stem_<c> and guide_<c>, where <c> is the
// CRC-32 of the .stm file (the weights of these kernels) that belongs to the engine: weights of another network would run without any error and give
// wrong depth. "" = the engine holds the stem.
std::string StemInput(const nvinfer1::ICudaEngine& engine) {
  for (int i = 0; i < engine.getNbIOTensors(); ++i) {
    const std::string n = engine.getIOTensorName(i);
    if (n.compare(0, 5, "stem_") == 0 && engine.getTensorIOMode(n.c_str()) == nvinfer1::TensorIOMode::kINPUT) return n;
  }
  return "";
}

std::string Crc32(const std::vector<char>& data) {                           // as Python's zlib.crc32, 8 hexadecimal digits
  uint32_t c = 0xffffffffu;
  for (const char b : data) {
    c ^= static_cast<uint8_t>(b);
    for (int k = 0; k < 8; ++k) c = (c >> 1) ^ ((c & 1u) ? 0xedb88320u : 0u);
  }
  char s[9];
  std::snprintf(s, sizeof s, "%08x", c ^ 0xffffffffu);
  return s;
}

// MD5 (RFC 1321) as 32 hexadecimal digits: the checksum that the scripts keep for every model file
std::string Md5(const std::vector<char>& data) {
  static const int R[16] = {7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21};
  uint32_t K[64], h[4] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u};
  for (int i = 0; i < 64; ++i) K[i] = static_cast<uint32_t>(std::floor(std::fabs(std::sin(i + 1.0)) * 4294967296.0));
  auto block = [&](const uint8_t* p) {
    uint32_t w[16], a = h[0], b = h[1], c = h[2], d = h[3];
    std::memcpy(w, p, 64);                                                   // (little-endian machines: x86, ARM)
    auto step = [&](int i, uint32_t f, int g) {
      f += a + K[i] + w[g];
      a = d; d = c; c = b;
      const int s = R[(i >> 4) * 4 + (i & 3)];
      b += (f << s) | (f >> (32 - s));
    };
    for (int i = 0; i < 16; ++i) step(i, (b & c) | (~b & d), i);
    for (int i = 16; i < 32; ++i) step(i, (d & b) | (~d & c), (5 * i + 1) & 15);
    for (int i = 32; i < 48; ++i) step(i, b ^ c ^ d, (3 * i + 5) & 15);
    for (int i = 48; i < 64; ++i) step(i, c ^ (b | ~d), (7 * i) & 15);
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
  };
  const uint8_t* p = reinterpret_cast<const uint8_t*>(data.data());
  const size_t n = data.size(), whole = n / 64 * 64, rest = n - whole, m = rest < 56 ? 64 : 128;
  for (size_t i = 0; i < whole; i += 64) block(p + i);
  uint8_t end[128] = {0};
  if (rest) std::memcpy(end, p + whole, rest);
  end[rest] = 0x80;
  const uint64_t bits = 8 * static_cast<uint64_t>(n);
  std::memcpy(end + m - 8, &bits, 8);
  for (size_t i = 0; i < m; i += 64) block(end + i);
  char s[33];
  for (int i = 0; i < 16; ++i) std::snprintf(s + 2 * i, 3, "%02x", (h[i / 4] >> (8 * (i % 4))) & 255u);
  return s;
}

// The checksum on record for a model file, "" = none: in <file>.json (engines: scripts/download_models.py and build_engine.py write it) or in
// <file without its extension>.json (the weights of the stages behind the network)
std::string RecordedMd5(const std::string& file) {
  for (const std::string& note : {file + ".json", file.substr(0, file.rfind('.')) + ".json"}) {
    try {
      std::ifstream f(note);
      if (!f) continue;
      const YAML::Node n = YAML::Load(f);                                    // (JSON is a subset of YAML)
      for (const char* key : {"shipped_md5", "md5"})
        if (n.IsMap() && n[key] && n[key].IsScalar()) return n[key].as<std::string>();
    } catch (const std::exception&) {                                        // a damaged note: as if there were none
    }
  }
  return "";
}

// The bytes of a model file; an error if they do not have the checksum on record: weights with a wrong bit run without any error and give wrong depth.
std::vector<char> ReadModel(const std::string& file, const std::string& cannot_open, bool* checked = nullptr) {
  std::ifstream f(file, std::ios::binary);
  if (!f) throw std::runtime_error(cannot_open);
  std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  const std::string want = RecordedMd5(file);
  if (checked) *checked = !want.empty();
  if (!want.empty() && Md5(b) != want)
    throw std::runtime_error(file + " is damaged or not the file its .json describes (another checksum): restore it from the repository, or run python3 scripts/download_models.py for an engine");
  return b;
}

// (asking TensorRT for a tensor by a name it does not have prints an error)
bool HasInput(const nvinfer1::ICudaEngine& engine, const char* name) {
  for (int i = 0; i < engine.getNbIOTensors(); ++i) {
    if (std::strcmp(engine.getIOTensorName(i), name) == 0) return engine.getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
  }
  return false;
}
bool HasOutput(const nvinfer1::ICudaEngine& engine, const char* name) {
  for (int i = 0; i < engine.getNbIOTensors(); ++i) {
    if (std::strcmp(engine.getIOTensorName(i), name) == 0) return engine.getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT;
  }
  return false;
}
}  // namespace

struct F7Pipeline::Impl {
  Options opt;
  TrtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  cudaStream_t stream = nullptr;
  GridCfg g, gf;                 // output grid, fine (input) grid
  bool hxon = false;             // round 36: the network on finer columns (Options::hx / grid_w)
  GridCfg gx, gfx;               // ... its output grid and its input grid
  bool tall = false;             // round 38: its pictures have more rows than the pipeline's (as the engine says)
  void* hx = nullptr;            // ... their kernel handles
  void* hfx = nullptr;
  void* h = nullptr;             // kernel handles
  void* hf = nullptr;
  void* refine = nullptr;        // fine refinement stage (null = off)
  void* refine2 = nullptr;       // R28 cascade: second stage, applied after the first (null = off)
  void* side = nullptr;          // round 34, refinement 4: the side choice (src/side_choice.cu; null = off)
  void* bstop = nullptr;         // round 34, refinement 4: the band-stop of the correction (src/band_stop.cu; null = off)
  bool seg = false;                                  // refinement 4: the same-surface window lookup is on
  cudaStream_t side_st = nullptr;                    // refinement 4: the protection detector's stream (forked after the head,
  cudaEvent_t side_fork = nullptr, side_join = nullptr;   // joined before the side choice's decision)
  std::map<std::string, std::pair<void*, size_t>> dev;  // device buffers by name
  std::vector<void*> pinned;
  float* h_q = nullptr;
  uint8_t* h_ok = nullptr;
  float* h_tr = nullptr;
  float* h_rig = nullptr;        // SetRig's page-locked staging buffer (allocated on first use; evaluation tools only)
  std::string description;
  cudaGraphExec_t graph = nullptr;      // pieces in (CPU preprocessing)
  cudaGraphExec_t graph_img = nullptr;  // unused (kept for the destructor)
  int runs = 0;
  bool graph_failed = false;
  bool gpu_pieces = false;
  int img_w = 0, img_h = 0;
  bool integrated = false;                          // Jetson: the GPU reads page-locked host memory directly (no upload)
  std::array<int, 16> blur_box{};                   // per camera x0, x1, y0, y1: the image part the resampling reads
  std::map<const void*, void*> mapped;              // image buffers: host pointer -> device pointer
  std::map<std::pair<const void*, bool>, cudaGraphExec_t> graphs_img;  // per image buffer and channel order
  // round 37, the direct form (Options::direct)
  bool direct = false;
  int form = 48;                                    // channels of the engine's input (48 = twice the column rate, 24 = native columns)
  void* stem = nullptr;                             // the stem kernels (null: the engine holds the stem)
  void* align = nullptr;                            // the comparison of both pictures inside the network's surfaces (null: a network without it)
  std::string stem_in, guide_in;                    // ... the engine's inputs they feed
  bool stem_half = false;                           // ... their output is fed as fp16 (an engine without INT8 at that input)
  bool guide_s8 = false;                            // ... the engine takes the guide as s8 C/32 (else fp16 HWC8)
  int logit_fmt = 0;                                // the engine's logits: 0 fp32 NCHW, 1 fp16 HWC8
  bool two = false;                                 // the network gives two values per cell (ds_head2)
  int n_logit = 64;                                 // channels of the network's shares
  GridCfg gd;                                       // the network's window on the pipeline's grid (224 x 256)
  void* hd = nullptr;                               // its kernel handle (warp, merge)
  void* ref256 = nullptr;                           // the refinement stage on that grid
  int cam8[8] = {0, 0, 0, 0, 0, 0, 0, 0};           // camera of every view
  std::array<std::vector<uint8_t>, 4> read_blocks;  // ReadBlocks()
  RigCalib rig;                                     // the calibration the tables were made from (SelfTest draws its camera pictures with it)
  std::array<cv::Mat, 4> keep;                      // ... and the body masks (empty: none)
  uint8_t* spare_images = nullptr;                  // SelfTest's image buffer, handed out by the next AllocImages()
  std::map<const void*, std::array<unsigned long long, 4>> tex;   // image buffer (host pointer) -> its four textures
  void *q_dev = nullptr, *tr_dev = nullptr;         // the output buffers h_q / h_tr as the GPU sees them
  int* h_bad = nullptr;                             // the head's flags for numbers that are not finite, host and GPU address
  void* bad_dev = nullptr;
  int n_bad = 0;
  // the second look: one more pair per run, a half view of one of the four with its rows enlarged
  int pairs = 4;                                    // pairs per run of the engine: 4, or 5 = with the second look
  int* h_place = nullptr;                           // its place (second_look.h), host and GPU address
  void* place_dev = nullptr;
  float* h_rows = nullptr;                          // the thin near things per row of the last set
  void* rows_dev = nullptr;
  float look_k = 0.f;                               // range [m] x disparity [grid pixels] of the rig's pairs (mean baseline)

  void* Alloc(const std::string& name, size_t bytes) {
    void* p = nullptr;
    Check(cudaMalloc(&p, bytes), ("cudaMalloc " + name).c_str());
    Check(cudaMemset(p, 0, bytes), "cudaMemset");
    dev[name] = {p, bytes};
    return p;
  }
  void* D(const char* name) { return dev.at(name).first; }
  void* Pinned(size_t bytes) {
    void* p = nullptr;
    Check(cudaMallocHost(&p, bytes), "cudaMallocHost");
    std::memset(p, 0, bytes);
    pinned.push_back(p);
    return p;
  }

  ~Impl() {
    if (stream) cudaStreamSynchronize(stream);
    if (graph) cudaGraphExecDestroy(graph);
    if (graph_img) cudaGraphExecDestroy(graph_img);
    for (auto& kv : graphs_img) cudaGraphExecDestroy(kv.second);
    context.reset();
    engine.reset();
    runtime.reset();
    for (auto& kv : tex) for (unsigned long long t : kv.second) ds_free_texture(t);
    if (hd) sph_destroy(hd);
    if (stem) sk_destroy(stem);
    if (align) da_layer_free(align);
    if (ref256) frf256_destroy(ref256);
    if (h) sph_destroy(h);
    if (hf) sph_destroy(hf);
    if (refine) frf_destroy(refine);
    if (refine2) frf_destroy(refine2);
    if (side) sc_destroy(side);
    if (side_fork) cudaEventDestroy(side_fork);
    if (side_join) cudaEventDestroy(side_join);
    if (side_st) cudaStreamDestroy(side_st);
    if (bstop) bs_destroy(bstop);
    for (auto& kv : dev) cudaFree(kv.second.first);
    for (void* p : pinned) cudaFreeHost(p);
    if (stream) cudaStreamDestroy(stream);
  }
};

F7Pipeline::F7Pipeline(const Options& opt, const RigCalib& rig) : impl_(new Impl) {
  Impl& m = *impl_;
  m.opt = opt;
  if (opt.grid_w % 32 != 0 || opt.grid_w < 0 || opt.grid_w > 512 || !(opt.hx >= 1.0 && opt.hx <= 4.0)) throw std::runtime_error("hx must be 1 .. 4 and grid_w a multiple of 32 up to 512");
  m.g = MakeGrid(1);
  m.gf = MakeGrid(2);
  m.hxon = opt.hx != 1.0 || (opt.grid_w != 0 && opt.grid_w != f7::kGridW);
  if (m.hxon) { m.gx = MakeGrid(1, opt.hx, opt.grid_w); m.gfx = MakeGrid(2, opt.hx, opt.grid_w); }
  if (m.gf.PH != f7::kPieceH || m.gf.PW != f7::kPieceW || m.g.H != f7::kWinH || m.g.WIN != f7::kWinW)
    throw std::runtime_error("internal: grid constants disagree");

  if (opt.direct) {
    const std::string why = WhyNotFast(opt);
    if (!why.empty()) throw std::runtime_error("the direct form of the stages does not support this configuration: " + why);
  }

  // ---- engine
  if (opt.engine_ops) {   // round 37: before the engine is read, its plugins must be known to TensorRT
    const std::string e = LoadEngineOps(opt.engine_ops_file);
    if (!e.empty()) throw std::runtime_error(e);
  }
  // TensorRT ends the process where CUDA cannot start (no GPU, no memory left): say so first
  void* probe = nullptr;
  Check(cudaMalloc(&probe, 1 << 20), "the GPU cannot be used");
  cudaFree(probe);
  bool checked = false;
  const std::vector<char> blob = ReadModel(opt.engine_path, "cannot open the TensorRT engine " + opt.engine_path + " (run python3 scripts/download_models.py, or build it with python3 scripts/build_engine.py" + (opt.engine_ops ? " --network " + FastNetworkOf(opt.engine_path) + ")" : std::string(")")), &checked);
  m.runtime.reset(nvinfer1::createInferRuntime(m.logger));
  if (!m.runtime) throw std::runtime_error("TensorRT: createInferRuntime failed");
  m.engine.reset(m.runtime->deserializeCudaEngine(blob.data(), blob.size()));
  if (!m.engine)
    throw std::runtime_error("TensorRT could not load " + opt.engine_path +
                             " (engines are specific to the GPU model and the TensorRT version" +
                             (opt.engine_ops ? ", and to the version of the kernel library: this one has " + EngineOpsVersion() : std::string()) +
                             "; or the file is damaged: python3 scripts/build_engine.py " + (opt.engine_ops ? "--network " + FastNetworkOf(opt.engine_path) + " " : std::string()) + "--force)");
  m.context.reset(m.engine->createExecutionContext());
  if (!m.context) throw std::runtime_error("TensorRT: createExecutionContext failed");

  auto dims = [&](const char* name) {
    const nvinfer1::Dims d = m.engine->getTensorShape(name);
    std::vector<int> v(d.d, d.d + std::max(d.nbDims, 0));
    return v;
  };
  auto expect = [&](const char* name, nvinfer1::DataType dt, const std::vector<int>& shape) {
    const auto got = dims(name);
    if (got != shape || m.engine->getTensorDataType(name) != dt) {
      std::ostringstream s;
      s << "engine tensor '" << name << "' has shape [";
      for (int v : got) s << v << ",";
      s << "] / type " << static_cast<int>(m.engine->getTensorDataType(name)) << ": not the F7 engine this node expects";
      throw std::runtime_error(s.str());
    }
  };
  if (opt.direct && m.hxon) {                                       // the rows of the network's pictures are those of the engine
    const std::string in = StemInput(*m.engine);
    const auto d = dims(in.empty() ? "input_lr" : in.c_str());
    const int gh = d.size() == 4 ? d[2] * (in.empty() ? 2 : 4) : 0;
    if (gh != f7::kGridH) {
      if (gh != 256 && gh != 288 && gh != 320) throw std::runtime_error("the engine " + opt.engine_path + " is for pictures of " + std::to_string(2 * gh) + " rows; the package knows 448, 512, 576 and 640");
      m.tall = true;
      m.gx = MakeGrid(1, opt.hx, opt.grid_w, gh); m.gfx = MakeGrid(2, opt.hx, opt.grid_w, gh);
    }
  }
  const GridCfg& ge = m.hxon ? m.gx : m.g;                          // the engine's grids
  const GridCfg& gef = m.hxon ? m.gfx : m.gf;
  const int gh4 = ge.RH / 4, gw4 = ge.RW / 4;                      // 56 x 72
  const int ih = gef.RH / 4, iw = gef.RW / 4;                      // 112 x 144
  if (opt.direct) {   // round 37: the forms the direct stages can feed and read
    m.direct = true;
    m.stem_in = StemInput(*m.engine);
    if (!m.stem_in.empty()) {                                                // an engine that starts behind the stem
      std::string sf = opt.stem_model;
      if (sf.empty()) sf = (opt.engine_path.size() > 5 && opt.engine_path.compare(opt.engine_path.size() - 5, 5, ".plan") == 0 ? opt.engine_path.substr(0, opt.engine_path.size() - 5) : opt.engine_path) + ".stm";
      std::ifstream wf(sf, std::ios::binary);
      if (!wf) throw std::runtime_error("cannot open the stem weights " + sf + " (this engine starts behind the stem)");
      m.opt.stem_model = sf;
      const std::vector<char> wb((std::istreambuf_iterator<char>(wf)), std::istreambuf_iterator<char>());
      const std::string tag = Crc32(wb);
      if (m.stem_in != "stem_" + tag || !HasInput(*m.engine, ("guide_" + tag).c_str()))
        throw std::runtime_error("the stem weights " + sf + " do not belong to the engine " + opt.engine_path + " (it asks for the file with the checksum " + m.stem_in.substr(5) +
                                 ", this one has " + tag + "): both must come from the same state of the package");
      m.guide_in = "guide_" + tag;
      m.stem = sk_create(wb.data(), wb.size());
      if (!m.stem || sk_set_rows(m.stem, ih) != 0) throw std::runtime_error(std::string("stem kernels: ") + sk_last_error());
      m.form = 32;
    } else {
      const auto in = dims("input_lr");
      m.form = in.size() == 4 && in[1] == 24 ? 24 : 48;
    }
    m.logit_fmt = m.engine->getTensorDataType("output_logit") == nvinfer1::DataType::kHALF ? 1 : 0;
    if (m.logit_fmt == 1 && m.engine->getTensorFormat("output_logit") != nvinfer1::TensorFormat::kHWC8)
      throw std::runtime_error("direct: fp16 logits must be in HWC8 layout");
  }
  if (m.stem) {
    if (dims(m.guide_in.c_str()).at(0) == 5) m.pairs = 5;                   // an engine for the four pairs and the second look
    SkCheck(sk_set_pairs(m.stem, m.pairs));
    m.stem_half = m.engine->getTensorDataType(m.stem_in.c_str()) == nvinfer1::DataType::kHALF;
    expect(m.stem_in.c_str(), m.stem_half ? nvinfer1::DataType::kHALF : nvinfer1::DataType::kINT8, {2 * m.pairs, 64, gh4, gw4});
    m.guide_s8 = m.engine->getTensorDataType(m.guide_in.c_str()) == nvinfer1::DataType::kINT8;
    expect(m.guide_in.c_str(), m.guide_s8 ? nvinfer1::DataType::kINT8 : nvinfer1::DataType::kHALF, {m.pairs, 64, gh4, gw4});
    if (m.engine->getTensorFormat(m.stem_in.c_str()) != (m.stem_half ? nvinfer1::TensorFormat::kHWC8 : nvinfer1::TensorFormat::kCHW32) ||
        m.engine->getTensorFormat(m.guide_in.c_str()) != (m.guide_s8 ? nvinfer1::TensorFormat::kCHW32 : nvinfer1::TensorFormat::kHWC8))
      throw std::runtime_error("direct: the engine's stem and guide inputs must be s8 C/32 or fp16 HWC8");
    if (m.guide_s8 && !(sk_guide_scale(m.stem) > 0.f)) throw std::runtime_error("direct: the engine takes the guide as s8, but " + m.opt.stem_model + " has no scale for it");
  } else {
    expect("input_lr", nvinfer1::DataType::kHALF, {8, m.form, ih, iw});
  }
  m.two = HasOutput(*m.engine, "output_two");                               // a network with two values per cell
  if (m.two && (!m.direct || !m.logit_fmt)) throw std::runtime_error("the engine " + opt.engine_path + " gives two values per cell: it needs the direct stages and fp16 logits");
  m.n_logit = m.two ? static_cast<int>(m.engine->getTensorShape("output_logit").d[1]) : 64;
  if (m.two && !opt.refine_model.empty() && !opt.refine_auto) throw std::runtime_error("this network runs without the refinement stage (it was not trained for it): leave refine_model out");
  if (m.two && m.n_logit != 144 && m.n_logit != 160 && m.n_logit != 176) throw std::runtime_error("the engine " + opt.engine_path + " gives two values per cell in a form that this package does not know");
  if (m.n_logit == 176) {                                                    // its answer is compared with the pictures once more (pair_align.h): a small layer with weights of its own
    if (!m.stem || m.pairs != 4 || (!opt.refine_model.empty() && !m.tall)) throw std::runtime_error("the engine " + opt.engine_path + ": a network with the comparison of the pictures needs an engine behind the stem, four pairs and, with a refinement stage, more rows than the grid");
    std::string af = m.opt.stem_model;
    if (af.size() > 4 && af.compare(af.size() - 4, 4, ".stm") == 0) af.resize(af.size() - 4);
    af += ".aln";
    const std::vector<char> ab = ReadModel(af, "cannot open the weights of the comparison stage " + af + " (this engine needs them)");
    uint32_t c = 0;
    if (ab.size() > 4) std::memcpy(&c, ab.data() + ab.size() - 4, 4);
    char tag[9];
    std::snprintf(tag, sizeof tag, "%08x", c);
    if (m.stem_in != std::string("stem_") + tag) throw std::runtime_error("the weights of the comparison stage " + af + " do not belong to the engine " + opt.engine_path + ": both must come from the same state of the package");
    m.align = da_layer(ab.data(), ab.size());
    if (!m.align) throw std::runtime_error(af + ": " + da_last_error());
  }
  expect("output_logit", m.logit_fmt ? nvinfer1::DataType::kHALF : nvinfer1::DataType::kFLOAT, {m.pairs, m.n_logit, gh4, gw4});
  if (m.two) expect("output_two", nvinfer1::DataType::kFLOAT, {m.pairs, 4, gh4, gw4});
  expect("output_x3", nvinfer1::DataType::kFLOAT, {m.pairs, 3, gh4, gw4});
  if (!m.stem && m.engine->getTensorFormat("input_lr") != nvinfer1::TensorFormat::kHWC8)
    throw std::runtime_error("engine input 'input_lr' is not in HWC8 layout: rebuild the engine with scripts/build_engine.py");

  // ---- stream, buffers
  Check(cudaStreamCreateWithFlags(&m.stream, cudaStreamNonBlocking), "cudaStreamCreate");
  if (m.direct) {   // the direct form's own (smaller) set of buffers; the tables come with EnableGpuPieces
    m.gd = MakeGrid(1, 1.0, 256);
    const size_t n1 = static_cast<size_t>(4) * m.gd.RH * m.gd.RW, nw = static_cast<size_t>(kWinPixels), np = m.pairs, nn = n1 / 4 * np;
    m.Alloc("lr", 2 * np * ih * iw * m.form * (m.stem ? 1 : 2));
    if (m.stem) {
      m.Alloc("stem", 2 * np * 64 * gh4 * gw4); m.Alloc("guide", np * 64 * gh4 * gw4 * 2);
      if (m.stem_half) m.Alloc("stem16", 2 * np * 64 * gh4 * gw4 * 2);
    }
    m.Alloc("grey", static_cast<size_t>(8) * m.gd.RH * m.gd.RW * 4 * 2);
    m.Alloc("vl", n1); m.Alloc("vr", n1); m.Alloc("wr", n1);
    m.Alloc("disp", nn * 4); m.Alloc("occ", nn * 4); m.Alloc("conf", nn * 4); m.Alloc("dr", n1 * 4);   // (the second look: the fifth of the first three)
    if (m.tall) {                                                            // the head's answer on the network's rows; the tables of the grey pair, which keeps the pipeline's
      for (const char* k : {"net_disp", "net_occ", "net_conf"}) m.Alloc(k, np * ge.RH * m.gd.RW * 4);
      m.Alloc("ctl_grey", static_cast<size_t>(8) * (m.gf.RH / 4 + 1) * (iw + 1) * 8); m.Alloc("cellmask_grey", static_cast<size_t>(8) * (m.gf.RH / 4) * iw * 4);
    }
    m.Alloc("logit", np * m.n_logit * gh4 * gw4 * (m.logit_fmt ? 2 : 4));
    if (m.two) m.Alloc("two", np * 4 * gh4 * gw4 * 4);
    if (m.align) { m.Alloc("al_grey", static_cast<size_t>(8) * 2 * ih * iw * 8); m.Alloc("al_work", da_workspace_bytes(4, gh4, gw4)); m.Alloc("al_out", da_result_bytes(4, gh4, gw4)); }
    m.Alloc("x3", np * 3 * gh4 * gw4 * 4);
    m.Alloc("tab", nw * 4); m.Alloc("state", nw);
    m.Alloc("ctl", static_cast<size_t>(8) * (ih + 1) * (iw + 1) * 8); m.Alloc("cellmask", static_cast<size_t>(8) * ih * iw * 4);
    auto mapped_out = [&](void** dev, size_t bytes) {
      void* h = nullptr;
      Check(cudaHostAlloc(&h, bytes, cudaHostAllocMapped), "cudaHostAlloc");
      std::memset(h, 0, bytes);
      m.pinned.push_back(h);
      Check(cudaHostGetDevicePointer(dev, h, 0), "cudaHostGetDevicePointer");
      return h;
    };
    m.h_q = static_cast<float*>(mapped_out(&m.q_dev, nw * 4)); m.h_tr = static_cast<float*>(mapped_out(&m.tr_dev, nw * 4));
    m.n_bad = m.pairs * ds_head_blocks(gh4, gw4);
    m.h_bad = static_cast<int*>(mapped_out(&m.bad_dev, static_cast<size_t>(m.n_bad) * sizeof(int)));
    if (m.pairs == 5) {
      m.h_place = static_cast<int*>(mapped_out(&m.place_dev, 3 * sizeof(int)));
      m.h_rows = static_cast<float*>(mapped_out(&m.rows_dev, static_cast<size_t>(4) * m.gd.RH * 8 * sizeof(float)));
      m.h_place[1] = m.gd.RH / 2;                                            // (the middle of the first pair until something thin is seen)
      for (int k = 0; k < 4; ++k) {
        const double *a = rig.cam[k].C, *b = rig.cam[(k + 1) & 3].C;
        m.look_k += static_cast<float>(0.25 * m.gd.pxr * std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])));
      }
    }
    m.h_ok = static_cast<uint8_t*>(m.Pinned(nw));
    float rh[16];
    RigArray(rig, rh);
    Check(cudaMemcpy(m.Alloc("rig", sizeof rh), rh, sizeof rh, cudaMemcpyHostToDevice), "rig upload");
    const GridCfg& g = m.gd;
    const size_t wsb = sph_workspace_bytes(g.RH, g.RW, g.RHF, g.H, g.WIN);
    m.hd = sph_create(m.Alloc("ws_direct", wsb), wsb, g.PH, g.PW, g.H, g.WIN, g.RH, g.RW, g.RHF, g.pxr, g.rpxr, g.rpxr_a, g.rpxr_f, g.K);
    if (!m.hd) throw std::runtime_error(std::string("sph_create: ") + sph_last_error());
    SphCheck(sph_set_body(m.hd, static_cast<float>(f7::kElC), static_cast<float>(f7::kAlphaC)), "sph_set_body");
    SphCheck(sph_geometry(m.hd, m.D("rig"), nullptr), "sph_geometry");
    const bool in_ok = m.stem ? m.context->setTensorAddress(m.stem_in.c_str(), m.D(m.stem_half ? "stem16" : "stem")) && m.context->setTensorAddress(m.guide_in.c_str(), m.D("guide"))
                              : m.context->setTensorAddress("input_lr", m.D("lr"));
    if (!in_ok || !m.context->setTensorAddress("output_logit", m.D("logit")) || !m.context->setTensorAddress("output_x3", m.D("x3")) ||
        (m.two && !m.context->setTensorAddress("output_two", m.D("two"))))
      throw std::runtime_error("TensorRT: setTensorAddress failed");
    if (!m.stem && HasInput(*m.engine, "input_l")) {                         // the left images again = the first half of input_lr
      expect("input_l", nvinfer1::DataType::kHALF, {4, m.form, ih, iw});
      if (m.engine->getTensorFormat("input_l") != nvinfer1::TensorFormat::kHWC8 || !m.context->setTensorAddress("input_l", m.D("lr")))
        throw std::runtime_error("direct: engine input input_l must be fp16 HWC8");
    }
    if (!opt.refine_model.empty() && !(m.two && opt.refine_auto)) {              // (the stage was trained behind the networks with one value per cell)
      const std::vector<char> rb = ReadModel(opt.refine_model, "cannot open the refinement weights " + opt.refine_model);
      const size_t rws = frf256_workspace_bytes(rb.data(), rb.size(), g.RH, g.RW, 4);
      if (rws == 0) throw std::runtime_error("refinement weights " + opt.refine_model + ": " + frf256_last_error());
      m.ref256 = frf256_create(rb.data(), rb.size(), m.Alloc("refine_ws", rws), rws, g.RH, g.RW, 4);
      if (!m.ref256 || frf256_set_nocopy(m.ref256, 1) != 0) throw std::runtime_error("refinement stage: " + std::string(frf256_last_error()));
    }
    std::ostringstream s;
    s << "Fast engine " << opt.engine_path << " (" << blob.size() / (1 << 20) << " MiB, " << (checked ? "checksum right" : "no checksum on record");
    if (opt.engine_ops) s << ", kernel library " << EngineOpsFile() << " " << EngineOpsVersion();
    s << "), direct stages: input " << gef.RH << (m.form == 48 ? "x1024" : "x512 (native columns)") << " sampled from the camera images in one step"
      << (m.stem ? ", stem and guide convolutions in CUDA kernels [" + m.opt.stem_model + "]" : std::string()) << ", grid " << g.RH << "x" << g.RW << ", logits "
      << (m.logit_fmt ? "fp16 HWC8" : "fp32") << "; ";
    if (m.ref256) s << frf256_describe(m.ref256) << " [" << opt.refine_model << "]";
    else s << (m.align ? "two values per cell, compared in both pictures" : "no refinement stage");
    m.description = s.str();
    return;
  }
  const size_t ng = static_cast<size_t>(4) * m.g.RH * m.g.RW, nf = static_cast<size_t>(4) * m.gf.RH * m.gf.RW;
  const size_t nw = static_cast<size_t>(kWinPixels);
  m.Alloc("pieces", 4 * PiecePreprocessor::PieceBytes());
  m.Alloc("rig", 16 * sizeof(float));
  m.Alloc("lr", static_cast<size_t>(8) * ih * iw * 48 * 2);
  m.Alloc("vl_fine", nf); m.Alloc("vr_fine", nf);
  if (m.hxon) {   // round 36: the engine's input at finer columns has its own masks; the pipeline's own fine pair feeds the refinement stage
    const size_t nx = static_cast<size_t>(4) * m.gx.RH * m.gx.RW, nfx = static_cast<size_t>(4) * m.gfx.RH * m.gfx.RW;
    m.Alloc("vlx_fine", nfx); m.Alloc("vrx_fine", nfx);
    m.Alloc("lr_std", static_cast<size_t>(8) * (m.gf.RH / 4) * (m.gf.RW / 4) * 48 * 2);
    m.Alloc("dispx", nx * 4); m.Alloc("occx", nx * 4); m.Alloc("confx", nx * 4);
  }
  m.Alloc("vl", ng); m.Alloc("vr", ng); m.Alloc("wr", ng);
  m.Alloc("disp", ng * 4); m.Alloc("occ", ng * 4); m.Alloc("conf", ng * 4); m.Alloc("dr", ng * 4);
  m.Alloc("logit", static_cast<size_t>(4) * 64 * gh4 * gw4 * 4);
  m.Alloc("x3", static_cast<size_t>(4) * 3 * gh4 * gw4 * 4);
  m.Alloc("q", nw * 4); m.Alloc("ok", nw); m.Alloc("tr", nw * 4);
  m.h_q = static_cast<float*>(m.Pinned(nw * 4));
  m.h_ok = static_cast<uint8_t*>(m.Pinned(nw));
  m.h_tr = static_cast<float*>(m.Pinned(nw * 4));

  float rig_host[16];
  RigArray(rig, rig_host);
  Check(cudaMemcpy(m.D("rig"), rig_host, sizeof rig_host, cudaMemcpyHostToDevice), "rig upload");

  // ---- kernels (one instance per grid)
  auto create = [&](const GridCfg& g, const char* name) {
    const size_t wsb = sph_workspace_bytes(g.RH, g.RW, g.RHF, g.H, g.WIN);
    void* ws = m.Alloc(std::string("ws_") + name, wsb);
    void* h = sph_create(ws, wsb, g.PH, g.PW, g.H, g.WIN, g.RH, g.RW, g.RHF, g.pxr, g.rpxr, g.rpxr_a, g.rpxr_f, g.K);
    if (!h) throw std::runtime_error(std::string("sph_create: ") + sph_last_error());
    SphCheck(sph_set_body(h, static_cast<float>(f7::kElC), static_cast<float>(f7::kAlphaC)), "sph_set_body");
    return h;
  };
  m.h = create(m.g, "grid");
  m.hf = create(m.gf, "fine");
  if (m.hxon) { m.hx = create(m.gx, "gridx"); m.hfx = create(m.gfx, "finex"); }
  SphCheck(sph_set_disp_offset(m.h, opt.disp_offset), "sph_set_disp_offset");

  if (!m.context->setTensorAddress("input_lr", m.D("lr")) || !m.context->setTensorAddress("output_logit", m.D("logit")) ||
      !m.context->setTensorAddress("output_x3", m.D("x3")))
    throw std::runtime_error("TensorRT: setTensorAddress failed");

  // ---- optional fine refinement stage (weights uploaded once here; its two kernels join the captured GPU stages)
  if (!opt.refine_model.empty()) {
    const std::vector<char> rb = ReadModel(opt.refine_model, "cannot open the refinement weights " + opt.refine_model + " (make them with scripts/export_refine.py)");
    const size_t wsb = frf_workspace_bytes(rb.data(), rb.size(), m.g.RH, m.g.RW, 4);
    if (wsb == 0) throw std::runtime_error("refinement weights " + opt.refine_model + ": " + frf_last_error());
    m.refine = frf_create(rb.data(), rb.size(), m.Alloc("refine_ws", wsb), wsb, m.g.RH, m.g.RW, 4);
    if (!m.refine) throw std::runtime_error("refinement stage: " + std::string(frf_last_error()));
    if (opt.refine_debug) {
      m.Alloc("disp_net", ng * 4);
      m.Alloc("disp_ref", ng * 4);
    }
    if (!opt.refine_model2.empty()) {  // R28 cascade: the second stage (own workspace), run after the first on its output
      const std::vector<char> rb2 = ReadModel(opt.refine_model2, "cannot open the second refinement weights " + opt.refine_model2);
      const size_t wsb2 = frf_workspace_bytes(rb2.data(), rb2.size(), m.g.RH, m.g.RW, 4);
      if (wsb2 == 0) throw std::runtime_error("refinement weights " + opt.refine_model2 + ": " + frf_last_error());
      m.refine2 = frf_create(rb2.data(), rb2.size(), m.Alloc("refine_ws2", wsb2), wsb2, m.g.RH, m.g.RW, 4);
      if (!m.refine2) throw std::runtime_error("second refinement stage: " + std::string(frf_last_error()));
    }
    if (!opt.side_model.empty() && m.hxon) throw std::runtime_error("refinement 4 does not run with finer columns (hx / grid_w)");
    if (!opt.side_model.empty()) {   // round 34, refinement 4: the side choice (needs this stage file and the protection detector)
      if (opt.protect_model.empty()) throw std::runtime_error("side_model (refinement 4) needs protect_model (the protection detector)");
      if (m.refine2) throw std::runtime_error("side_model (refinement 4) runs one stage only (no refine_model2)");
      if (!opt.gate) throw std::runtime_error("side_model (refinement 4) needs the head's gate on");
      const std::vector<char> sb = ReadModel(opt.side_model, "cannot open the side-choice weights " + opt.side_model + " (make them with scripts/export_side.py)");
      if (sc_create(sb.data(), sb.size(), rb.data(), rb.size(), 4, m.g.RH, m.g.RW, &m.side) != 0)
        throw std::runtime_error("side choice " + opt.side_model + ": " + sc_last_error());
      float gr = 0.f, gd = 0.f, gl = 0.f, mthr = 0.f, vthr = 0.f;
      sc_settings(m.side, &gr, &gd, &gl, &mthr, &vthr);
      if (std::fabs(gr - opt.gate_ratio) > 1e-6f || std::fabs(gd - opt.gate_diff) > 1e-6f || std::fabs(gl - opt.gate_live) > 1e-9f)
        throw std::runtime_error("side choice " + opt.side_model + ": trained for another head gate");
      if (opt.protect_thr > 0.f && std::fabs(opt.protect_thr - mthr) > 1e-6f)
        throw std::runtime_error("side_model (refinement 4) sets the protection threshold itself (" + std::to_string(mthr) +
                                 "): leave protect_threshold at 0");
      if (opt.side_features && sc_keep_features(m.side, 1) != 0) throw std::runtime_error(std::string("side choice: ") + sc_last_error());
      Check(cudaStreamCreateWithFlags(&m.side_st, cudaStreamNonBlocking), "cudaStreamCreate (side)");
      Check(cudaEventCreateWithFlags(&m.side_fork, cudaEventDisableTiming), "cudaEventCreate");
      Check(cudaEventCreateWithFlags(&m.side_join, cudaEventDisableTiming), "cudaEventCreate");
    }
    if (!opt.protect_model.empty()) {  // R30: the learned protection mask, on the FIRST stage only (a second stage keeps the full rule:
                                       // masking both passes loses thin structures, round 30 DEV)
      const std::vector<char> pb = ReadModel(opt.protect_model, "cannot open the protection detector " + opt.protect_model + " (make it with scripts/export_protect.py)");
      const size_t wsp = frf_protect_bytes(pb.data(), pb.size(), m.g.RH, m.g.RW, 4);
      if (wsp == 0) throw std::runtime_error("protection detector " + opt.protect_model + ": " + frf_last_error());
      float thr = opt.protect_thr, vthr = 0.f;
      if (m.side) sc_settings(m.side, nullptr, nullptr, nullptr, &thr, &vthr);   // refinement 4: the .fsc's thresholds
      if (frf_set_protect(m.refine, pb.data(), pb.size(), thr, m.Alloc("protect_ws", wsp), wsp) != 0)
        throw std::runtime_error("protection detector: " + std::string(frf_last_error()));
      if (m.side && frf_protect_external(m.refine, vthr) != 0)   // refinement 4: run densely before the side choice, two masks
        throw std::runtime_error("protection detector (refinement 4): " + std::string(frf_last_error()));
    }
    if (opt.band_stop) {             // round 34, refinement 4: band-stop of the correction (round 31 form te 0.04, ws 0.10, py 4:3-2:3-2:2, hb 3)
      const int lev[6] = {4, 3, 2, 3, 2, 2};
      if (bs_create(4, m.g.RH, m.g.RW, 0.04f, 0.10f, 3, lev, 3, &m.bstop) != 0) throw std::runtime_error(std::string("band-stop: ") + bs_last_error());
      m.Alloc("disp_b", ng * 4);
    }
    if (opt.refine4_debug) {
      m.Alloc("r4_c5", ng * 12); m.Alloc("r4_mask", ng); m.Alloc("r4_side", ng * 12); m.Alloc("r4_code", ng);
      m.Alloc("r4_stage", ng * 4); m.Alloc("r4_pass2", ng * 4); m.Alloc("r4_bs", ng * 4);
      if (m.side && opt.side_features) {
        size_t fb = 0;
        sc_debug(m.side, "feat", &fb);
        m.Alloc("r4_feat", fb);
      }
    }
  }  // (refine_model2 without refine_model: ignored, the pipeline runs without any stage; noted in Describe())
  // round 34, refinement 4's window lookup (with a stage only: without refine_model every refinement-4 option is ignored, as
  // protect_model is, and noted in Describe())
  m.seg = m.refine && opt.seg_ratio > 0.f;
  if (m.seg) m.Alloc("seg_ws", sph_fuse_seg_bytes(m.h));

  std::ostringstream s;
  s << "F7 engine " << opt.engine_path << " (" << blob.size() / (1 << 20) << " MiB), grid " << m.g.RH << "x" << m.g.RW << " (rendered " << m.g.RHF
    << " rows, area mode " << sph_area_mode(m.h) << "), input " << m.gf.RH << "x" << m.gf.RW << " from pieces " << m.gf.PH << "x" << m.gf.PW
    << ", windows " << m.g.H << "x" << m.g.WIN << ", gate " << (opt.gate ? "on" : "off") << ", blend " << (opt.blend ? "on" : "off") << ", fill "
    << opt.fill_radius;
  if (m.hxon)   // round 36: the network's own input on finer columns
    s << "; network at " << opt.hx << " x the column rate: its input " << m.gfx.RH << "x" << m.gfx.RW << " (pair windows of " << m.gx.RW << " columns)";
  if (m.refine) s << "; " << frf_describe(m.refine) << " [" << opt.refine_model << "]";
  if (m.refine2) s << "; then " << frf_describe(m.refine2) << " [" << opt.refine_model2 << "]";
  if (!m.refine && !opt.refine_model2.empty()) s << "; second stage " << opt.refine_model2 << " IGNORED (no first stage)";
  if (m.refine && !opt.protect_model.empty()) s << " [protection: " << opt.protect_model << (m.refine2 ? ", first stage only]" : "]");
  if (!m.refine && !opt.protect_model.empty()) s << "; protection detector " << opt.protect_model << " IGNORED (no stage)";
  if (m.side) s << "; REFINEMENT 4: " << sc_describe(m.side) << " [" << opt.side_model << "]";
  if (m.refine && opt.pass2_tau > 0.f) s << "; second smoothing pass tau " << opt.pass2_tau;
  if (m.bstop) s << "; band-stop of the correction";
  if (m.seg) s << "; same-surface window lookup (ratio " << opt.seg_ratio << ")";
  if (!m.refine && (!opt.side_model.empty() || opt.pass2_tau > 0.f || opt.band_stop || opt.seg_ratio > 0.f))
    s << "; refinement-4 options IGNORED (no stage)";
  if (opt.disp_offset != 0.f) s << "; disparity offset " << opt.disp_offset << " px";
  m.description = s.str();
}

F7Pipeline::~F7Pipeline() = default;

bool F7Pipeline::ApplyMode(Options* o, const std::string& mode, const std::string& dir, std::string* err) {
  auto path = [&](const char* f) { return dir.empty() ? std::string(f) : dir + "/" + f; };
  if (mode == "f7") {
    o->refine_model.clear(); o->refine_model2.clear(); o->protect_model.clear(); o->side_model.clear();
    o->pass2_tau = 0.f; o->band_stop = false; o->seg_ratio = 0.f;
    return true;
  }
  if (mode == "refine") {
    if (o->refine_model.empty() || o->refine_model == "auto") {
      o->refine_model = path("f7_refine_r26_fast.frf");
      o->refine_auto = true;
      o->refine_auto_dir = dir;
    }
    o->side_model.clear(); o->pass2_tau = 0.f; o->band_stop = false; o->seg_ratio = 0.f;
    return true;
  }
  if (mode == "refine4") {
    o->refine_model = path("f7_refine_r28_xsm65_p1.frf");
    o->refine_model2.clear();
    o->protect_model = path("f7_protect_r30.fpd");
    o->protect_thr = 0.f;
    o->side_model = path("f7_side_r33.fsc");
    o->pass2_tau = 0.15f; o->pass2_sigma = 1.5f;
    o->band_stop = true;
    o->seg_ratio = 1.1f;
    o->disp_offset = 0.f;
    return true;
  }
  if (err) *err = "unknown depth mode \"" + mode + "\" (f7, refine or refine4)";
  return false;
}

std::string F7Pipeline::EngineFileForMode(const std::string& mode, const std::string& network) {
  return (IsFastNetwork(network) ? "f8" : network) + (mode == "refine4" ? "_b224_s2d_t6s.plan" : "_b224_s2d.plan");
}

// ---- round 37, the fast form
std::string F7Pipeline::FastEngineFile(const std::string& mode, const std::string& network, double columns, bool second_look) {
  if (!IsFastNetwork(network) || columns != 2.0 || (mode != "f7" && mode != "refine")) return "";
  if (second_look) return network == "f9" ? "f9_b224_s2d_c20_look_ops.plan" : "";      // (f10 has no engine for a fifth pair)
  return network + "_b224_s2d_c20_ops.plan";
}
std::string F7Pipeline::FastNetworkOf(const std::string& file) {
  const size_t at = file.find_last_of('/') == std::string::npos ? 0 : file.find_last_of('/') + 1;
  return file.compare(at, 4, "f10_") == 0 ? "f10" : "f9";
}
bool F7Pipeline::IsFastEngineFile(const std::string& file) {
  const std::string e = "_ops.plan";
  return file.size() >= e.size() && file.compare(file.size() - e.size(), e.size(), e) == 0;
}
std::string F7Pipeline::WhyNotFast(const Options& o) {
  if (o.hx != 2.0 || o.grid_w != 512) return "it needs the network at twice the column rate on 512 columns (columns 2)";
  if (!o.side_model.empty() || o.band_stop || o.pass2_tau > 0.f || o.seg_ratio > 0.f) return "refinement 4 is not supported";
  if (!o.refine_model2.empty()) return "a second refinement stage (refine_model2) is not supported";
  if (!o.protect_model.empty()) return "a protection mask (protect_model) is not supported";
  if (o.disp_offset != 0.f) return "a disparity offset (disp_offset) is not supported";
  if (!o.blend || o.fill_radius > 3 || o.fill_radius < 0) return "it always merges by weight, with a fill radius of at most 3";
  if (o.refine_debug) return "debug copies of the refinement stage are not supported";
  return "";
}
void F7Pipeline::SetFast(Options* o, const std::string& engine_path) {
  o->engine_path = engine_path;
  o->engine_ops = true;
  o->direct = true;
  const std::string look = "_look_ops.plan";                                 // the engine with the second look shares the stem's weights with the one without
  if (o->stem_model.empty() && engine_path.size() > look.size() && engine_path.compare(engine_path.size() - look.size(), look.size(), look) == 0)
    o->stem_model = engine_path.substr(0, engine_path.size() - look.size()) + "_ops.stm";
  if (o->refine_auto) o->refine_model = (o->refine_auto_dir.empty() ? "" : o->refine_auto_dir + "/") + "f7_refine_r37c2b.frf";
}

uint8_t* F7Pipeline::AllocPieces() { return static_cast<uint8_t*>(impl_->Pinned(4 * PiecePreprocessor::PieceBytes())); }

std::string F7Pipeline::Describe() const { return impl_->description; }

// The tables of the direct form. The validity maps are the piece chain's own (its kernels, run once here on an empty image: lens
// tables + body masks -> pieces' alpha -> both rectifications), so the coverage is exactly what the per-set chain gives.
void F7Pipeline::EnableDirect(const RigCalib& rig, const std::array<cv::Mat, 4>& keep) {
  Impl& m = *impl_;
  const int W = rig.cam[0].width, H = rig.cam[0].height;
  const size_t np = static_cast<size_t>(f7::kPieceH) * f7::kPieceW;
  const GridCfg gf = MakeGrid(2), gfx = MakeGrid(2, 2.0, 512);              // (the validity maps; a picture with more rows takes them row by row)
  std::vector<uint8_t> alpha(4 * np * 4, 0);
  for (int k = 0; k < 4; ++k) {
    if (rig.cam[k].width != W || rig.cam[k].height != H) throw std::runtime_error("GPU preprocessing: the four cameras must have the same resolution");
    cv::Mat kc;
    if (!keep[k].empty()) {
      if (keep[k].cols != W || keep[k].rows != H || keep[k].type() != CV_8UC1)
        throw std::runtime_error("body mask of camera " + std::to_string(k) + " must be 8-bit, " + std::to_string(W) + " x " + std::to_string(H));
      kc = keep[k].isContinuous() ? keep[k] : keep[k].clone();
    }
    const PieceTable t = BuildPieceTable(rig.cam[k], kc.empty() ? nullptr : kc.data);
    for (size_t i = 0; i < np; ++i) alpha[(k * np + i) * 4 + 3] = t.ok[i] ? 255 : 0;
  }
  struct Tmp {   // setup-only device buffers
    std::vector<void*> v;
    void* Get(size_t n) { void* p = nullptr; Check(cudaMalloc(&p, n), "cudaMalloc (setup)"); v.push_back(p); return p; }
    ~Tmp() { for (void* p : v) cudaFree(p); }
  } tmp;
  void* pieces = tmp.Get(alpha.size());
  Check(cudaMemcpy(pieces, alpha.data(), alpha.size(), cudaMemcpyHostToDevice), "alpha upload");
  auto masks = [&](const GridCfg& g, std::vector<uint8_t>* l, std::vector<uint8_t>* r) {   // validity of both cameras on a fine grid
    const size_t n = static_cast<size_t>(4) * g.RH * g.RW, wsb = sph_workspace_bytes(g.RH, g.RW, g.RHF, g.H, g.WIN);
    void* h = sph_create(tmp.Get(wsb), wsb, g.PH, g.PW, g.H, g.WIN, g.RH, g.RW, g.RHF, g.pxr, g.rpxr, g.rpxr_a, g.rpxr_f, g.K);
    if (!h) throw std::runtime_error(std::string("sph_create: ") + sph_last_error());
    void *a = tmp.Get(n), *b = tmp.Get(n), *lr = tmp.Get(static_cast<size_t>(8) * (g.RH / 4) * (g.RW / 4) * 96);
    int e = sph_set_body(h, static_cast<float>(f7::kElC), static_cast<float>(f7::kAlphaC));
    if (!e) e = sph_rectify_tex_s2d(h, m.D("rig"), pieces, lr, a, b, nullptr);
    const cudaError_t c = cudaDeviceSynchronize();
    sph_destroy(h);
    SphCheck(e, "validity maps");
    Check(c, "validity maps");
    l->resize(n); r->resize(n);
    Check(cudaMemcpy(l->data(), a, n, cudaMemcpyDeviceToHost), "validity maps");
    Check(cudaMemcpy(r->data(), b, n, cudaMemcpyDeviceToHost), "validity maps");
  };
  std::vector<uint8_t> vl, vr, vlx, vrx;
  masks(gf, &vl, &vr);
  masks(gfx, &vlx, &vrx);
  const int NCX = 256, X0 = 32;                                            // cells of 4 rows x 2 native columns; first native column of the window
  // masks and control points of a picture with `rows` rows over the same view: a row takes the validity of the map's row in which its centre lies
  auto tables = [&](int rows, std::vector<uint32_t>* cm, std::vector<float>* ctl) {
    cm->assign(static_cast<size_t>(8) * (rows / 4) * NCX, 0u);
    for (int v = 0; v < 8; ++v) {
      const uint8_t *a = (v < 4 ? vl : vr).data() + static_cast<size_t>(v & 3) * gf.RH * gf.RW, *b = (v < 4 ? vlx : vrx).data() + static_cast<size_t>(v & 3) * gfx.RH * gfx.RW;
      for (int y = 0; y < rows; ++y) {
        const size_t s = static_cast<size_t>((2 * y + 1) * gf.RH / (2 * rows));
        uint32_t* row = &(*cm)[(static_cast<size_t>(v) * (rows / 4) + y / 4) * NCX];
        for (int x = 0; x < 512; ++x)
          if (a[s * gf.RW + X0 + x]) row[x / 2] |= 1u << ((y & 3) * 2 + (x & 1));
        for (int x = 0; x < 1024; ++x)
          if (b[s * gfx.RW + x]) row[x / 4] |= 1u << (8 + (y & 3) * 4 + (x & 3));
      }
    }
    *ctl = direct_map::ControlPoints(rig, rows, 512, gf.rpxr, rows == gf.RH ? gf.rpxr_a : gf.rpxr_a * rows / gf.RH, 4, 2);
  };
  std::vector<uint32_t> cm;
  std::vector<float> ctl;
  if (m.tall) {                                                              // the grey pair of the refinement stage keeps the pipeline's rows
    tables(gf.RH, &cm, &ctl);
    Check(cudaMemcpy(m.D("cellmask_grey"), cm.data(), cm.size() * 4, cudaMemcpyHostToDevice), "cell masks");
    Check(cudaMemcpy(m.D("ctl_grey"), ctl.data(), ctl.size() * 4, cudaMemcpyHostToDevice), "control points");
  }
  const int NCY = m.gfx.RH / 4;
  tables(m.gfx.RH, &cm, &ctl);
  Check(cudaMemcpy(m.D("cellmask"), cm.data(), cm.size() * 4, cudaMemcpyHostToDevice), "cell masks");
  Check(cudaMemcpy(m.D("ctl"), ctl.data(), ctl.size() * 4, cudaMemcpyHostToDevice), "control points");
  m.rig = rig;
  m.keep = keep;
  const auto fr = direct_map::PairFrames(rig, f7::kAlphaC);
  for (int v = 0; v < 8; ++v) m.cam8[v] = fr[v & 3].cam[v >> 2];
  // ReadBlocks: around the four control points of every cell of which a sample counts, as far as a sample reaches (its taps lie 1.1 pixels aside and are blended
  // from the pixels around them), and a little farther
  constexpr float kReach = 5.f;
  const int BW = (W + 15) / 16, BH = (H + 15) / 16;
  for (auto& b : m.read_blocks) b.assign(static_cast<size_t>(BW) * BH, 0);
  for (int v = 0; v < 8; ++v)
    for (int y = 0; y < NCY; ++y)
      for (int x = 0; x < NCX; ++x) {
        if (!cm[(static_cast<size_t>(v) * NCY + y) * NCX + x]) continue;
        const float* c = &ctl[((static_cast<size_t>(v) * (NCY + 1) + y) * (NCX + 1) + x) * 2];
        float lo[2] = {c[0], c[1]}, hi[2] = {c[0], c[1]};
        for (const float* p : {c + 2, c + 2 * (NCX + 1), c + 2 * (NCX + 2)})
          for (int a = 0; a < 2; ++a) { lo[a] = std::min(lo[a], p[a]); hi[a] = std::max(hi[a], p[a]); }
        const int x0 = std::max(0, static_cast<int>(std::floor((lo[0] - kReach) / 16))), x1 = std::min(BW - 1, static_cast<int>(std::floor((hi[0] + kReach) / 16)));
        const int y0 = std::max(0, static_cast<int>(std::floor((lo[1] - kReach) / 16))), y1 = std::min(BH - 1, static_cast<int>(std::floor((hi[1] + kReach) / 16)));
        for (int j = y0; j <= y1; ++j)
          for (int i = x0; i <= x1; ++i) m.read_blocks[m.cam8[v]][static_cast<size_t>(j) * BW + i] = 1;
      }
  // the 224 x 256 grid's validity: all four native pixels (sph_minpool2)
  std::vector<uint8_t> gl(static_cast<size_t>(4) * m.gd.RH * m.gd.RW), gr(gl.size());
  for (int p = 0; p < 4; ++p)
    for (int y = 0; y < m.gd.RH; ++y)
      for (int x = 0; x < m.gd.RW; ++x) {
        const size_t f = (static_cast<size_t>(p) * gf.RH + 2 * y) * gf.RW + X0 + 2 * x, o = (static_cast<size_t>(p) * m.gd.RH + y) * m.gd.RW + x;
        gl[o] = vl[f] & vl[f + 1] & vl[f + gf.RW] & vl[f + gf.RW + 1];
        gr[o] = vr[f] & vr[f + 1] & vr[f + gf.RW] & vr[f + gf.RW + 1];
      }
  Check(cudaMemcpy(m.D("vl"), gl.data(), gl.size(), cudaMemcpyHostToDevice), "vl");
  Check(cudaMemcpy(m.D("vr"), gr.data(), gr.size(), cudaMemcpyHostToDevice), "vr");
  if (ds_merge_tables(m.hd, m.D("vl"), m.D("vr"), m.opt.fill_radius, m.D("tab"), m.D("state")) != 0) throw std::runtime_error(std::string("ds_merge_tables: ") + ds_last_error());
  Check(cudaMemcpy(m.h_ok, m.D("state"), kWinPixels, cudaMemcpyDeviceToHost), "state");
  for (int i = 0; i < kWinPixels; ++i) m.h_ok[i] = std::min<uint8_t>(m.h_ok[i], 2);
  m.img_w = W; m.img_h = H;
  m.gpu_pieces = true;
  int dev = 0, integ = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
  m.integrated = integ != 0;
  if (!m.integrated) m.Alloc("images", static_cast<size_t>(4) * H * W * 4);
}

// The direct form from the engine's input ("lr", "grey") to the disparity of the grid; the stages go to the pipeline's stream.
void* F7Pipeline::DirectNetwork(const std::function<void(double*)>& mark, F7Timing* T) {
  Impl& m = *impl_;
  cudaStream_t st = m.stream;
  if (m.stem) {
    if (m.pairs == 5) SlCheck(sl_image(m.D("lr"), m.place_dev, m.pairs, m.gfx.RH / 4, st));
    if (sk_run(m.stem, m.D("lr"), m.D("stem"), st) != 0 || (m.guide_s8 ? sk_guide_s8 : sk_guide)(m.stem, m.D("lr"), m.D("guide"), st) != 0 ||
        (m.stem_half && sk_to_half(m.stem, m.D("stem"), m.D("stem16"), st) != 0))
      throw std::runtime_error(std::string("stem kernels: ") + sk_last_error());
    mark(&T->rectify_ms);                                                   // (reported as "rectify": the direct form has no such stage)
  }
  if (!m.context->enqueueV3(st)) throw std::runtime_error("TensorRT: enqueueV3 failed");
  mark(&T->engine_ms);
  void *hd = m.D(m.tall ? "net_disp" : "disp"), *ho = m.D(m.tall ? "net_occ" : "occ"), *hc = m.D(m.tall ? "net_conf" : "conf");
  const int gh4 = m.gx.RH / 4, gw4 = m.gx.RW / 4, gate = m.opt.gate ? 1 : 0;
  if (m.align && da_run(m.align, m.D("al_grey"), m.D("logit"), m.D("x3"), m.D("two"), 4, gh4, gw4, m.D("al_work"), m.D("al_out"), st) != 0) throw std::runtime_error(std::string("da_run: ") + da_last_error());
  if ((m.two ? ds_head2(m.D("logit"), m.n_logit, m.D("x3"), m.D("two"), m.align ? m.D("al_out") : nullptr, m.pairs, gh4, gw4, gate, 0.7f, m.opt.safe_share, m.opt.fair_trust, hd, ho, hc, m.bad_dev, st)
             : ds_head(m.D("logit"), m.logit_fmt, m.D("x3"), m.pairs, gh4, gw4, m.opt.gate_ratio, m.opt.gate_diff, m.opt.gate_live, gate, 0.7f, hd, ho, hc, m.bad_dev, st)) != 0 ||
      (m.tall && ds_rows(m.D("net_disp"), m.D("net_occ"), m.D("net_conf"), m.pairs, m.gx.RH, m.gd.RH, m.gd.RW, 0.7f, m.two && m.opt.safe_share > 0.f, m.D("disp"), m.D("occ"), m.D("conf"), st) != 0))
    throw std::runtime_error(std::string("ds_head: ") + ds_last_error());
  if (m.pairs == 5) {   // thin things inside 4.5 m draw the next look, those inside 2 m with full weight; readings nearer than 0.3 m are not taken from it
    SlCheck(sl_thin(m.D("disp"), m.D("vl"), m.gfx.RH / 4, m.look_k / 4.5f, m.look_k / 2.f, m.rows_dev, st));
    SlCheck(sl_merge(m.D("disp"), m.D("occ"), m.D("conf"), m.place_dev, m.pairs, m.gfx.RH / 4, 0.7f, 0.1f, m.look_k / 0.3f, st));
  }
  mark(&T->head_ms);
  if (!m.ref256) return m.D("disp");
  if (frf256_run(m.ref256, m.D("grey"), m.D("vl"), m.D("vr"), m.D("disp"), m.D("occ"), m.D("conf"), st) != 0)
    throw std::runtime_error(std::string("frf_run: ") + frf256_last_error());
  mark(&T->refine_ms);
  return frf256_output(m.ref256);
}

namespace {
// SelfTest's pictures: the pairs at twice the column rate, 448 rows x 1024 columns; right(x) = left(x + shift); a square with a texture of its own
// and kTestStep more shift. A network with more rows gets them resampled
constexpr int kTestH = 448, kTestW = 1024, kTestStep = 40, kTestY0 = 96, kTestY1 = 224, kTestX0 = 640, kTestX1 = 864;
constexpr int kTestShift[4] = {24, 48, 88, 136};
constexpr int kTestRight = 90, kTestTrust = 70;            // per cent that a sound network reaches with a wide margin and a wrong one does not

// one colour of a texture, 8 bit: bilinear noise on five scales, and in every tile of 48 x 48 a square of 13 x 13 that is all 0 or all 255: every colour
// reaches both ends of its range, over areas that survive the resampling, and at other places than the other two colours
std::vector<uint8_t> TestTexture(uint32_t seed, int h, int w) {
  std::vector<float> sum(static_cast<size_t>(h) * w, 0.f);
  const int step[5] = {4, 8, 16, 32, 64};
  const float gain[5] = {0.5f, 0.7f, 0.8f, 0.8f, 0.6f};
  uint32_t s = seed * 2654435761u + 12345u;
  for (int o = 0; o < 5; ++o) {
    const int gh = h / step[o] + 2, gw = w / step[o] + 2;
    std::vector<float> n(static_cast<size_t>(gh) * gw);
    for (float& v : n) {                                                     // xorshift
      s ^= s << 13; s ^= s >> 17; s ^= s << 5;
      v = static_cast<float>(s >> 8) * (2.f / 16777215.f) - 1.f;
    }
    for (int y = 0; y < h; ++y) {
      const int y0 = y / step[o];
      const float fy = static_cast<float>(y % step[o]) / step[o];
      const float *a = &n[static_cast<size_t>(y0) * gw], *b = a + gw;
      float* d = &sum[static_cast<size_t>(y) * w];
      for (int x = 0; x < w; ++x) {
        const int x0 = x / step[o];
        const float fx = static_cast<float>(x % step[o]) / step[o];
        d[x] += gain[o] * ((1 - fy) * ((1 - fx) * a[x0] + fx * a[x0 + 1]) + fy * ((1 - fx) * b[x0] + fx * b[x0 + 1]));
      }
    }
  }
  std::vector<uint8_t> t(sum.size());
  for (size_t i = 0; i < t.size(); ++i) t[i] = static_cast<uint8_t>(std::lround(std::min(std::max(127.5f + 57.4f * sum[i], 0.f), 255.f)));
  for (int y = 0; y + 48 <= h; y += 48) {
    for (int x = 0; x + 48 <= w; x += 48) {
      s ^= s << 13; s ^= s >> 17; s ^= s << 5;
      const int y0 = y + static_cast<int>((s >> 8) % 35u), x0 = x + static_cast<int>((s >> 16) % 35u);
      for (int i = 0; i < 13; ++i) std::memset(&t[static_cast<size_t>(y0 + i) * w + x0], (s & 32u) ? 255 : 0, 13);
    }
  }
  return t;
}

uint16_t Half(float v) {                                                     // to nearest; only used for |v| <= 1
  const uint16_t sign = v < 0 ? 0x8000 : 0;
  v = std::fabs(v);
  if (v < 6.103515625e-5f) return static_cast<uint16_t>(sign | std::lround(v * 16777216.f));
  int e;
  const float f = std::frexp(v, &e);                                         // v = f 2^e, f in [0.5, 1)
  return static_cast<uint16_t>(sign + ((e + 13) << 10) + std::lround(f * 2048.f));   // (the leading bit of f adds the missing 1 to the exponent)
}

float Float(uint16_t h) {                                                    // fp16 -> float (finite values)
  const int e = (h >> 10) & 31;
  const float v = e ? std::ldexp(static_cast<float>(1024 + (h & 1023)), e - 25) : std::ldexp(static_cast<float>(h & 1023), -24);
  return (h & 0x8000u) ? -v : v;
}

// The camera pictures of SelfTest: what the four cameras see in a room without furniture, the body in it, its walls covered with the texture (8 mm per
// texel). Distances from the mean of the camera centres [m].
constexpr float kRoomLo[3] = {-1.9f, -2.3f, -1.2f}, kRoomHi[3] = {2.6f, 1.7f, 1.6f};
constexpr int kRoomTex = 512;
constexpr float kRoomTexel = 0.008f;
constexpr int kRoomLevels = 6;                             // the network's input may differ by so many of 255 grey levels from the value computed here
constexpr float kRoomError = 2.f;                          // of 100 points 90 must be so close to the wall [per cent of the distance]
constexpr int kRoomPoints = 60;                            // so many per cent of the pixels whose place on the wall a neighbouring camera sees as well must give a point
constexpr int kRoomShared = 1000;                          // a window with fewer such pixels is not judged

struct Room {
  double o[3] = {0, 0, 0};                                                   // the mean of the camera centres
  std::array<std::vector<uint8_t>, 3> tex;                                   // blue, green, red
  explicit Room(const RigCalib& rig) {
    for (const CameraCalib& c : rig.cam)
      for (int i = 0; i < 3; ++i) o[i] += c.C[i] / 4;
    for (int i = 0; i < 3; ++i) tex[i] = TestTexture(static_cast<uint32_t>(101 + i), kRoomTex, kRoomTex);
  }
  // the distance from p (body frame) along d (length 1) to the wall, and which one: 2 axis + (1 = its upper side)
  float Wall(const double p[3], const float d[3], int* side) const {
    float t = 1e9f;
    for (int a = 0; a < 3; ++a) {
      if (std::fabs(d[a]) < 1e-6f) continue;
      const float s = ((d[a] > 0 ? kRoomHi[a] : kRoomLo[a]) - static_cast<float>(p[a] - o[a])) / d[a];
      if (s < t) { t = s; *side = 2 * a + (d[a] > 0); }
    }
    return t;
  }
  // the picture of a camera, blue green red
  cv::Mat Picture(const CameraCalib& c) const {
    // the lens backwards: for an image radius (in focal lengths, without the non-radial terms) the sine of the angle from the axis over the radius, and
    // the cosine. Outside the lens's limit the picture repeats its edge
    constexpr int N = 4096;
    CameraCalib lens = c;
    lens.fx = 1; lens.cx = 0; lens.p1 = lens.p2 = lens.s = 0;
    std::vector<double> radius(N + 1);
    for (int i = 0; i <= N; ++i) {
      const double th = c.theta_limit * i / N, P[3] = {std::sin(th), 0.0, std::cos(th)};
      double v, a;
      ProjectFisheye(lens, P, &radius[i], &v, &a);
    }
    std::vector<float> sn(N + 2), cs(N + 2);
    const double rmax = radius[N];
    for (int i = 0, j = 0; i <= N; ++i) {
      const double want = rmax * i / N;
      while (j < N - 1 && radius[j + 1] < want) ++j;
      const double f = (want - radius[j]) / std::max(radius[j + 1] - radius[j], 1e-12), th = c.theta_limit * (j + std::min(std::max(f, 0.0), 1.0)) / N;
      sn[i] = static_cast<float>(i ? std::sin(th) / want : 1.0 * c.theta_limit / N / radius[1]);
      cs[i] = static_cast<float>(std::cos(th));
    }
    sn[N + 1] = sn[N]; cs[N + 1] = cs[N];
    cv::Mat out(c.height, c.width, CV_8UC3);
    for (int y = 0; y < c.height; ++y) {
      uint8_t* q = out.ptr<uint8_t>(y);
      const float yn = static_cast<float>((y - c.cy) / c.fy);
      for (int x = 0; x < c.width; ++x, q += 3) {
        const float xn = static_cast<float>((x - c.cx) / c.fx), r2 = xn * xn + yn * yn;
        const float xi = xn - static_cast<float>(2 * c.p1 * xn * yn + c.p2 * (r2 + 2 * xn * xn) + c.s * yn), yi = yn - static_cast<float>(c.p1 * (r2 + 2 * yn * yn) + 2 * c.p2 * xn * yn);
        const float rad = std::sqrt(xi * xi + yi * yi), w = std::min(rad / static_cast<float>(rmax), 1.f) * N, over = std::max(rad / static_cast<float>(rmax), 1.f);
        const int i = static_cast<int>(w);
        const float f = w - i, s = (sn[i] + f * (sn[i + 1] - sn[i])) / over, z = cs[i] + f * (cs[i + 1] - cs[i]), v[3] = {s * xi, s * yi, z};
        float d[3];
        for (int a = 0; a < 3; ++a) d[a] = static_cast<float>(c.R[a][0]) * v[0] + static_cast<float>(c.R[a][1]) * v[1] + static_cast<float>(c.R[a][2]) * v[2];
        int side = 0;
        const float t = Wall(c.C, d, &side);
        const int a = side / 2, a1 = a == 0 ? 1 : 0, a2 = a == 2 ? 1 : 2;
        const float u = (static_cast<float>(c.C[a1] - o[a1]) + t * d[a1]) / kRoomTexel + 2048.f + 83.f * side, h = (static_cast<float>(c.C[a2] - o[a2]) + t * d[a2]) / kRoomTexel + 2048.f + 131.f * side;
        const int u0 = static_cast<int>(u), h0 = static_cast<int>(h);
        const float fu = u - u0, fh = h - h0;
        const int ua = u0 & (kRoomTex - 1), ub = (u0 + 1) & (kRoomTex - 1), ha = (h0 & (kRoomTex - 1)) * kRoomTex, hb = ((h0 + 1) & (kRoomTex - 1)) * kRoomTex;
        for (int k = 0; k < 3; ++k) {
          const uint8_t* T = tex[k].data();
          q[k] = static_cast<uint8_t>((1 - fh) * ((1 - fu) * T[ha + ua] + fu * T[ha + ub]) + fh * ((1 - fu) * T[hb + ua] + fu * T[hb + ub]) + 0.5f);
        }
      }
    }
    return out;
  }
};
}  // namespace

std::string F7Pipeline::SelfTest(std::string* report) {
  Impl& m = *impl_;
  if (!m.direct || !m.gpu_pieces) return "the self-test needs the direct form with its tables (EnableGpuPieces)";
  // ---- the pictures, as the engine's input and the refinement stage's grey pair
  uint16_t half[256];
  for (int i = 0; i < 256; ++i) half[i] = Half(i / 127.5f - 1.f);
  const int RN = m.gfx.RH, NCY = kTestH / 4, NCX = kTestW / 4, C = m.form, P = C == 32 ? 1 : 2;            // the network's picture rows; cells of the grey pair; channels per cell; bytes per value
  std::vector<uint8_t> lr(static_cast<size_t>(2) * m.pairs * (RN / 4) * NCX * C * P, 0);
  std::vector<uint16_t> grey(static_cast<size_t>(8) * 2 * NCY * NCX * 4), grey_net(m.align ? static_cast<size_t>(8) * 2 * (RN / 4) * NCX * 4 : 0);
  auto at = [RN](const std::vector<uint8_t>& t, int y, int x) -> int {       // a picture at the network's row y: between its two nearest rows
    if (RN == kTestH) return t[static_cast<size_t>(y) * kTestW + x];
    const int q = std::max((2 * y + 1) * kTestH - RN, 0), y0 = q / (2 * RN), f = q % (2 * RN), y1 = std::min(y0 + 1, kTestH - 1);
    return (t[static_cast<size_t>(y0) * kTestW + x] * (2 * RN - f) + t[static_cast<size_t>(y1) * kTestW + x] * f + RN) / (2 * RN);
  };
  std::array<std::future<void>, 4> jobs;
  for (int p = 0; p < 4; ++p) {
    jobs[p] = std::async(std::launch::async, [&, p]() {
      std::array<std::vector<uint8_t>, 3> view[2];
      for (int c = 0; c < 3; ++c) {
        const int TW = kTestW + 256, bw = kTestX1 - kTestX0, bh = kTestY1 - kTestY0;
        const std::vector<uint8_t> t = TestTexture(static_cast<uint32_t>(8 * p + c + 1), kTestH, TW), b = TestTexture(static_cast<uint32_t>(8 * p + c + 5), bh, bw);
        for (int e = 0; e < 2; ++e) {
          std::vector<uint8_t>& v = view[e][c];
          v.resize(static_cast<size_t>(kTestH) * kTestW);
          for (int y = 0; y < kTestH; ++y) std::memcpy(&v[static_cast<size_t>(y) * kTestW], &t[static_cast<size_t>(y) * TW + (e ? kTestShift[p] : 0)], kTestW);
          for (int y = 0; y < bh; ++y)
            std::memcpy(&v[static_cast<size_t>(y + kTestY0) * kTestW + kTestX0 - (e ? kTestShift[p] + kTestStep : 0)], &b[static_cast<size_t>(y) * bw], bw);
        }
      }
      for (int e = 0; e < 2; ++e) {
        const size_t base = static_cast<size_t>(p + m.pairs * e) * (RN / 4) * NCX;
        for (int y = 0; y < RN; ++y) {
          for (int x = 0; x < kTestW; ++x) {
            const size_t cell = base + static_cast<size_t>(y / 4) * NCX + x / 4;
            for (int c = 0; c < 3; ++c) {
              if (C == 48) {
                reinterpret_cast<uint16_t*>(lr.data())[cell * 48 + c * 16 + (y & 3) * 4 + (x & 3)] = half[at(view[e][c], y, x)];
              } else if (!(x & 1)) {                                         // native columns: the mean of the two fine ones
                const int v = (at(view[e][c], y, x) + at(view[e][c], y, x + 1) + 1) / 2, ch = c * 8 + (y & 3) * 2 + ((x >> 1) & 1);
                if (C == 32) lr[cell * 32 + ch] = static_cast<uint8_t>(v - 128);
                else reinterpret_cast<uint16_t*>(lr.data())[cell * 24 + ch] = half[v];
              }
            }
          }
        }
        for (int y = 0; y < RN && m.align; ++y) {                            // the grey pair of the comparison stage: the network's rows
          for (int x = 0; x < kTestW; x += 2) {
            int g = 0;
            for (int c = 0; c < 3; ++c) g += (at(view[e][c], y, x) + at(view[e][c], y, x + 1) + 1) / 2;
            grey_net[(static_cast<size_t>(p + 4 * e) * 2 * (RN / 4) * NCX + static_cast<size_t>(y / 2) * NCX + x / 4) * 4 + (y & 1) * 2 + ((x >> 1) & 1)] = Half(g / 382.5f - 1.f);
          }
        }
        for (int y = 0; y < kTestH; ++y) {                                   // the refinement stage's grey pair: always 448 rows
          for (int x = 0; x < kTestW; x += 2) {
            const size_t o = static_cast<size_t>(y) * kTestW + x;
            int g = 0;
            for (int c = 0; c < 3; ++c) g += view[e][c][o] + view[e][c][o + 1];
            grey[(static_cast<size_t>(p + 4 * e) * 2 * NCY * NCX + static_cast<size_t>(y / 2) * NCX + x / 4) * 4 + (y & 1) * 2 + ((x >> 1) & 1)] = Half(g / 765.f - 1.f);
          }
        }
      }
    });
  }
  for (auto& j : jobs) j.get();
  Check(cudaMemcpy(m.D("lr"), lr.data(), std::min(lr.size(), m.dev.at("lr").second), cudaMemcpyHostToDevice), "self-test input");
  Check(cudaMemcpy(m.D("grey"), grey.data(), grey.size() * 2, cudaMemcpyHostToDevice), "self-test input");
  if (m.align) Check(cudaMemcpy(m.D("al_grey"), grey_net.data(), grey_net.size() * 2, cudaMemcpyHostToDevice), "self-test input");
  // ---- the network (with the second look: at the middle of the first pair)
  if (m.pairs == 5) { m.h_place[0] = 0; m.h_place[1] = m.gd.RH / 2; m.h_place[2] = 1; }
  F7Timing T;
  void* d = DirectNetwork([](double*) {}, &T);
  Check(cudaStreamSynchronize(m.stream), "self-test");
  const int GH = m.gd.RH, GW = m.gd.RW;                                      // 224 x 256: 2 rows and 4 columns of the pictures per pixel
  const size_t n = static_cast<size_t>(4) * GH * GW;
  std::vector<float> net(n), disp(n), occ(n), conf(n);
  Check(cudaMemcpy(net.data(), m.D("disp"), n * 4, cudaMemcpyDeviceToHost), "self-test output");      // the network's own disparity ...
  Check(cudaMemcpy(disp.data(), d, n * 4, cudaMemcpyDeviceToHost), "self-test output");               // ... and the refined one
  Check(cudaMemcpy(occ.data(), m.D("occ"), n * 4, cudaMemcpyDeviceToHost), "self-test output");
  Check(cudaMemcpy(conf.data(), m.D("conf"), n * 4, cudaMemcpyDeviceToHost), "self-test output");
  // ---- right = within a quarter of a grid pixel of the made shift, trusted = trust >= 0.7; each away from the edges of the square and of the
  // picture. The network's own output counts: the refinement stage mends errors on such pictures and would hide a wrong network
  double worst_net = 100, worst_right = 100, worst_trust = 100;
  int where = 0;
  for (int p = 0; p < 4; ++p) {
    for (int part = 0; part < 2; ++part) {
      size_t all = 0, right_net = 0, right = 0, trusted = 0;
      for (int y = 8; y < GH - 8; ++y) {
        for (int x = kTestShift[p] / 4 + 10; x < GW - 8; ++x) {
          const bool in = y >= kTestY0 / 2 + 6 && y < kTestY1 / 2 - 6 && x >= kTestX0 / 4 + 6 && x < kTestX1 / 4 - 6;
          const bool near_it = y >= kTestY0 / 2 - 8 && y < kTestY1 / 2 + 8 && x >= (kTestX0 - kTestStep) / 4 - 16 && x < kTestX1 / 4 + 8;
          if (part ? !in : near_it) continue;
          const size_t i = (static_cast<size_t>(p) * GH + y) * GW + x;
          ++all;
          const float made = (kTestShift[p] + part * kTestStep) / 4.f;
          right_net += std::fabs(net[i] - made) <= 0.25f;                    // (false for a value that is not a number)
          right += std::fabs(disp[i] - made) <= 0.25f;
          trusted += occ[i] * conf[i] >= 0.7f;
        }
      }
      const double w = 100.0 * right_net / all, r = 100.0 * right / all, t = 100.0 * trusted / all;
      if (std::min(w, r) < std::min(worst_net, worst_right)) where = 2 * p + part;
      worst_net = std::min(worst_net, w);
      worst_right = std::min(worst_right, r);
      worst_trust = std::min(worst_trust, t);
    }
  }
  char refined[64] = "", buf[320];                                             // (mode f7 has no refinement stage)
  if (m.ref256) std::snprintf(refined, sizeof refined, ", %.1f %% after the refinement", worst_right);
  std::snprintf(buf, sizeof buf, "four made-up image pairs, the worst of eight regions: %.1f %% of the disparities right from the network%s, %.1f %% of the pixels trusted", worst_net, refined, worst_trust);
  if (report) *report = buf;
  if (!(worst_net >= kTestRight && worst_right >= kTestRight && worst_trust >= kTestTrust))
    return std::string("the self-test failed: ") + buf + " (pair " + std::to_string(where / 2) + (where & 1 ? ", the square" : "") +
           "; needed: " + std::to_string(kTestRight) + " % right and " + std::to_string(kTestTrust) +
           " % trusted): the engine, the kernel library and the weights do not belong together, or the GPU computes wrongly";
  std::string more;
  const std::string wrong = CameraTest(&more);
  if (!wrong.empty()) return "the self-test failed: " + wrong;
  if (report) *report += "; " + more;
  return "";
}

// SelfTest's second part, from camera pictures to points, through everything a set goes through in flight: PackImage, the camera textures, ds_sample with the
// rig's tables, stem, engine, head, refinement, warp, merge, cloud. The cameras see a made-up room.
//   1. The network's input (and the refinement's grey pair) against the same values computed here from the calibration and the pictures: no sample may
//      be off by more than kRoomLevels grey levels. This is what finds a wrapped, inverted or exchanged colour: depth alone hardly shows it.
//   2. The points of every camera's window: 90 of 100 no farther from the wall than kRoomError % of its distance, and points from at least
//      kRoomPoints % of the covered pixels at trust 0.7.
std::string F7Pipeline::CameraTest(std::string* report) {
  Impl& m = *impl_;
  const int W = m.img_w, H = m.img_h;
  const Room room(m.rig);
  uint8_t* const images = AllocImages();
  std::array<cv::Mat, 4> pictures;
  {
    std::array<std::future<void>, 4> jobs;
    for (int k = 0; k < 4; ++k)
      jobs[k] = std::async(std::launch::async, [&, k]() {
        pictures[k] = room.Picture(m.rig.cam[k]);
        PackImage(pictures[k], PiecePreprocessor::Encoding::kBgr, 4, images + static_cast<size_t>(k) * H * W * 4);
      });
    for (auto& j : jobs) j.get();
  }
  F7Timing T;
  const Output out = RunDirect(images, &T);
  // ---- 1. the samples: every 5th row and 7th column of the eight views (steps that meet every place within a cell)
  std::vector<uint8_t> lr, gb, mb, mg;
  Debug("lr", &lr); Debug("cellmask", &mb);
  if (m.ref256) Debug("grey", &gb);
  if (m.tall) Debug("cellmask_grey", &mg);
  const uint16_t *half = reinterpret_cast<const uint16_t*>(lr.data()), *grey = m.ref256 ? reinterpret_cast<const uint16_t*>(gb.data()) : nullptr;
  const int NCX = kTestW / 4, C = m.form, fine = C == 48 ? 2 : 1;                        // cells of a row; channels per cell; sampled columns per native one
  const GridCfg gf = MakeGrid(2);
  const auto frames = direct_map::PairFrames(m.rig, f7::kAlphaC);
  float taps[8];
  ds_taps(taps);
  struct Seen { size_t n = 0, low[3] = {0, 0, 0}, high[3] = {0, 0, 0}; double off = 0; int view = 0, y = 0, x = 0, c = 0; };
  std::array<std::future<Seen>, 8> parts;
  for (int v = 0; v < 8; ++v) {
    parts[v] = std::async(std::launch::async, [&, v]() {
      Seen s;
      const uint8_t* img = pictures[m.cam8[v]].data;                         // blue green red, without gaps between the rows
      auto off = [&](double d, int y, int x, int c) {
        if (!std::isfinite(d)) d = 1e6;                                      // a value that is not a number
        if (d > s.off) { s.off = d; s.view = v; s.y = y; s.x = x; s.c = c; }
      };
      // the network's picture; if it has other rows than the grey pair, then the grey pair
      for (int part = 0; part < (m.tall && grey ? 2 : 1); ++part) {
      const int rows = part ? kTestH : m.gfx.RH;
      const uint32_t* mask = reinterpret_cast<const uint32_t*>((part ? mg : mb).data());
      for (int y = 0; y < rows; y += 5) {
        for (int x = 0; x < 512 * fine; x += 7) {
          const int cx = x / (2 * fine), i = y & 3, j = x % (2 * fine);
          const size_t cell = (static_cast<size_t>(v) * (rows / 4) + y / 4) * NCX + cx, shown = cell + (v < 4 ? 0 : m.pairs - 4) * static_cast<size_t>(rows / 4) * NCX;
          const bool seen = (mask[cell] >> (fine == 2 ? 8 + i * 4 + j : i * 2 + j)) & 1u;
          double want[3] = {0, 0, 0}, pu = 0, pv = 0;                        // red, green, blue; a direction the camera does not see is black
          if (seen) direct_map::GridToFisheye(m.rig, frames, v, y, (x + 0.5) / fine - 0.5, rows, 512, gf.rpxr, part ? gf.rpxr_a : m.gfx.rpxr_a, &pu, &pv);
          for (int k = 0; seen && k < 4; ++k) {
            const double a = pu + taps[2 * k], b = pv + taps[2 * k + 1], a0 = std::floor(a), b0 = std::floor(b), fa = a - a0, fb = b - b0;
            for (int q = 0; q < 4; ++q) {
              const int px = std::min(std::max(static_cast<int>(a0) + (q & 1), 0), W - 1), py = std::min(std::max(static_cast<int>(b0) + (q >> 1), 0), H - 1);
              const double w = ((q & 1) ? fa : 1 - fa) * ((q >> 1) ? fb : 1 - fb) / 4;
              for (int c = 0; c < 3; ++c) want[c] += w * img[(static_cast<size_t>(py) * W + px) * 3 + 2 - c];
            }
          }
          s.n += seen && !part;
          for (int c = 0; !part && c < 3; ++c) {
            const double got = C == 32 ? static_cast<uint8_t>(lr[shown * 32 + c * 8 + i * 2 + j] + 128) : 127.5 * (Float(half[shown * C + (C == 48 ? c * 16 + i * 4 + j : c * 8 + i * 2 + j)]) + 1.0);
            off(std::fabs(got - want[c]), y, x, c);
            s.low[c] += seen && want[c] <= 0.25; s.high[c] += want[c] >= 254.75;
          }
          if (grey && fine == 1 && rows == kTestH)
            off(std::fabs(127.5 * (Float(grey[((static_cast<size_t>(v) * (rows / 2) + y / 2) * NCX + cx) * 4 + (y & 1) * 2 + j]) + 1.0) - (want[0] + want[1] + want[2]) / 3), y, x, 3);
        }
      }
      }
      return s;
    });
  }
  Seen all;
  for (auto& f : parts) {
    const Seen s = f.get();
    all.n += s.n;
    for (int c = 0; c < 3; ++c) { all.low[c] += s.low[c]; all.high[c] += s.high[c]; }
    if (s.off > all.off) { all.off = s.off; all.view = s.view; all.y = s.y; all.x = s.x; all.c = s.c; }
  }
  const size_t ends = std::min(std::min(std::min(all.low[0], all.low[1]), all.low[2]), std::min(std::min(all.high[0], all.high[1]), all.high[2]));
  // ---- 2. the points
  const CloudBuilder cloud(m.rig);
  CloudOptions co;
  co.trust_min = 0.7f; co.range_min = 0.05f; co.stride = 2;
  // Depth needs a second camera: a pixel counts only if a neighbouring camera sees its place on the wall too, inside its lens limit and beside its body
  // mask. (A lens limit under 75 deg or a mask over half of a picture leaves many pixels to one camera alone; that is no fault of the engine.)
  std::vector<float> ones(kWinPixels, 1.f), metre(kWinPixels, static_cast<float>(f7::kK));
  CloudOptions all_pixels = co;
  all_pixels.trust_min = 0.f; all_pixels.stride = 4;
  double worst_error = 0, worst_share = 100;
  int where = 0, judged = 0;
  // the same error of the disparity is a larger one of the distance with a shorter baseline: a small rig gets a wider limit
  double base = 0;
  for (int k = 0; k < 4; ++k) {
    const double *a = m.rig.cam[k].C, *b = m.rig.cam[(k + 1) & 3].C;
    base += 0.25 * std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
  }
  const double limit = kRoomError * std::min(3.0, std::max(1.0, 0.10 / std::max(base, 1e-3)));
  const double broken = BrokenShare(out, T);
  // twice: as in flight, and from the network's own disparity, because the refinement stage mends errors on such pictures and would hide a wrong head
  for (int own = 0; own < (m.ref256 ? 2 : 1); ++own) {
  if (own) {
    SphCheck(sph_warp(m.hd, m.D("disp"), m.D("vl"), m.D("dr"), m.D("wr"), m.stream), "sph_warp");
    if (ds_merge(m.hd, m.D("tab"), m.D("state"), m.D("disp"), m.D("dr"), m.D("wr"), m.D("occ"), m.D("conf"), m.two && m.opt.safe_share > 0.f, m.q_dev, m.tr_dev, m.stream) != 0)
      throw std::runtime_error(std::string("ds_merge: ") + ds_last_error());
    Check(cudaStreamSynchronize(m.stream), "self-test");
  }
  for (int k = 0; k < 4; ++k) {
    std::vector<float> xyz, error, at;
    cloud.Append(k, Output{metre.data(), out.state, ones.data()}, all_pixels, &at);          // every fourth pixel's point at 1 m: its direction
    size_t shared = 0;
    for (size_t i = 0; i < at.size() / 3; ++i) {
      float d[3];
      for (int a = 0; a < 3; ++a) d[a] = at[3 * i + a] - static_cast<float>(m.rig.cam[k].C[a]);
      int side = 0;
      const float t = room.Wall(m.rig.cam[k].C, d, &side);
      bool seen = false;
      for (int j = 1; j < 4 && !seen; j += 2) {
        const CameraCalib& c = m.rig.cam[(k + j) & 3];
        double p[3] = {0, 0, 0}, u, v, th;
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) p[a] += c.R[b][a] * (m.rig.cam[k].C[b] + t * d[b] - c.C[b]);
        ProjectFisheye(c, p, &u, &v, &th);
        const cv::Mat& mask = m.keep[(k + j) & 3];
        seen = th <= c.theta_limit && u >= 0 && v >= 0 && u < W - 1 && v < H - 1 && (mask.empty() || mask.at<uint8_t>(static_cast<int>(v), static_cast<int>(u)) != 0);
      }
      shared += seen;
    }
    shared *= 4;                                                              // (the points are counted at every second pixel)
    if (shared < static_cast<size_t>(kRoomShared)) continue;
    ++judged;
    const size_t n = cloud.Append(k, out, co, &xyz);
    for (size_t i = 0; i < n; ++i) {
      float d[3], l = 0;
      for (int a = 0; a < 3; ++a) { d[a] = xyz[3 * i + a] - static_cast<float>(m.rig.cam[k].C[a]); l += d[a] * d[a]; }
      l = std::sqrt(l);
      for (float& a : d) a /= l;
      int side = 0;
      error.push_back(100.f * std::fabs(l / room.Wall(m.rig.cam[k].C, d, &side) - 1.f));
    }
    if (n) std::nth_element(error.begin(), error.begin() + n * 9 / 10, error.end());
    const double e = n ? error[n * 9 / 10] : 100.0, s = std::min(100.0, 100.0 * n / shared);
    if ((e > limit && e > worst_error) || (s < kRoomPoints && s < worst_share)) where = k;
    worst_error = std::max(worst_error, e);
    worst_share = std::min(worst_share, s);
  }
  }
  if (judged == 0) return "no camera sees anything that its neighbour sees as well (calibration, lens limit, body masks)";
  std::memset(images, 0, static_cast<size_t>(4) * H * W * 4);
  m.spare_images = images;                                                   // the caller's next AllocImages() gets this buffer
  char buf[400];
  std::snprintf(buf, sizeof buf, "camera pictures of a made-up room: the network's input right to %.1f of 255 levels; in the worst of the four windows 90 %% of the points within %.1f %% of the true distance, points from %.1f %% of the pixels that two cameras see",
                all.off, worst_error, worst_share);
  if (report) *report = buf;
  if (all.n < 1000 || ends < 20) return std::string(buf) + ": too little of the pictures was seen for a check (" + std::to_string(all.n) + " samples, " + std::to_string(ends) + " at one end of the range)";
  if (all.off > kRoomLevels) {
    static const char* const kName[4] = {"red", "green", "blue", "the grey pair"};
    return std::string(buf) + " (camera " + std::to_string(m.cam8[all.view]) + ", view " + std::to_string(all.view) + ", row " + std::to_string(all.y) + ", column " + std::to_string(all.x) + ", " +
           kName[all.c] + "; allowed: " + std::to_string(kRoomLevels) + " levels): the sampling of the camera images is wrong";
  }
  if (broken > 0) return std::string(buf) + ": the network gives numbers that are not finite";
  if (!(worst_error <= limit && worst_share >= kRoomPoints)) {
    char need[120];
    std::snprintf(need, sizeof need, " (camera %d; needed: within %.1f %%, from %d %% of the pixels)", where, limit, kRoomPoints);
    return std::string(buf) + need + ": the path from the camera images to the points is wrong";
  }
  return "";
}

F7Pipeline::Counts F7Pipeline::Count(const Output& o, int window, float trust_min) {
  const int n = kWinPixels / 4;
  const float *q = o.q + static_cast<size_t>(window) * n, *tr = o.trust + static_cast<size_t>(window) * n;
  const uint8_t* st = o.state + static_cast<size_t>(window) * n;
  constexpr float kMax = std::numeric_limits<float>::max();
  int all = 0, bad = 0, empty = 0, trusted = 0;
  for (int i = 0; i < n; ++i) {                                                // (without a jump, for the compiler's vectors)
    const int m = st[i] == 1;
    all += m;
    bad += m & !((std::fabs(q[i]) <= kMax) & (std::fabs(tr[i]) <= kMax));      // (false for "not a number" as well)
    empty += m & (q[i] == 0.f) & (tr[i] == 0.f);
    trusted += m & (tr[i] >= trust_min);
  }
  return Counts{all, bad, empty, trusted};
}

double F7Pipeline::BrokenShare(const std::array<Counts, 4>& windows, const F7Timing& t) {
  size_t all = 0, bad = 0, empty = 0;
  for (const Counts& c : windows) { all += c.measured; bad += c.broken; empty += c.empty; }
  if (all == 0) return t.broken;
  if (2 * empty > all) bad += empty;
  return std::max(t.broken, static_cast<double>(bad) / all);
}

double F7Pipeline::BrokenShare(const Output& o, const F7Timing& t) {
  std::array<Counts, 4> c;
  for (int k = 0; k < 4; ++k) c[k] = Count(o, k, 1.f);
  return BrokenShare(c, t);
}

F7Pipeline::Output F7Pipeline::RunDirect(const uint8_t* host, F7Timing* timing) {
  Impl& m = *impl_;
  cudaStream_t st = m.stream;
  const bool staged = m.opt.stage_timing && timing;
  auto t0 = Clock::now(), tp = t0;
  auto mark = [&](double* slot) {
    if (!staged) return;
    Check(cudaStreamSynchronize(st), "stage sync");
    const auto t = Clock::now();
    *slot = Ms(tp, t);
    tp = t;
  };
  F7Timing local;
  F7Timing& T = timing ? *timing : local;
  T = F7Timing();
  const auto it = m.tex.find(host);
  if (it == m.tex.end()) throw std::runtime_error("direct: RunImages needs a buffer from AllocImages");
  const unsigned long long* tex = it->second.data();
  auto gpu = [&]() {
    if (ds_sample(m.D("ctl"), m.D("cellmask"), tex, m.cam8, m.gfx.RH / 4, m.gfx.RW / 4, m.form, m.pairs, m.D("lr"), m.align ? m.D("al_grey") : m.ref256 && !m.tall ? m.D("grey") : nullptr, st) != 0 ||
        (m.ref256 && m.tall && ds_sample(m.D("ctl_grey"), m.D("cellmask_grey"), tex, m.cam8, m.gf.RH / 4, m.gfx.RW / 4, 0, 4, nullptr, m.D("grey"), st) != 0))
      throw std::runtime_error(std::string("ds_sample: ") + ds_last_error());
    mark(&T.pieces_ms);
    void* d = DirectNetwork(mark, &T);
    SphCheck(sph_warp(m.hd, d, m.D("vl"), m.D("dr"), m.D("wr"), st), "sph_warp");
    mark(&T.warp_ms);
    if (ds_merge(m.hd, m.D("tab"), m.D("state"), d, m.D("dr"), m.D("wr"), m.D("occ"), m.D("conf"), m.two && m.opt.safe_share > 0.f, m.q_dev, m.tr_dev, st) != 0)
      throw std::runtime_error(std::string("ds_merge: ") + ds_last_error());
    mark(&T.merge_ms);
  };
  std::fill(m.h_bad, m.h_bad + m.n_bad, 0);
  if (m.pairs == 5) {
    sl_choose(m.h_rows, m.gfx.RH / 4, m.h_place);                                          // from what the set before showed
    if (m.h_place[2]) { T.look_pair = m.h_place[0]; T.look_row = m.h_place[1]; }
  }
  if (!m.integrated) Check(cudaMemcpyAsync(m.D("images"), host, static_cast<size_t>(4) * m.img_h * m.img_w * 4, cudaMemcpyHostToDevice, st), "images upload");
  mark(&T.upload_ms);
  cudaGraphExec_t& graph = m.graphs_img[std::make_pair(static_cast<const void*>(host), true)];
  if (staged || !m.opt.cuda_graph || m.graph_failed || m.runs == 0) {
    gpu();
  } else {
    if (!graph) {
      cudaGraph_t g = nullptr;
      bool ok = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
      std::string err;
      if (ok) {
        try { gpu(); } catch (const std::exception& e) { err = e.what(); ok = false; }
        const cudaError_t e2 = cudaStreamEndCapture(st, &g);
        ok = ok && e2 == cudaSuccess && g != nullptr && cudaGraphInstantiate(&graph, g, 0) == cudaSuccess;
        if (g) cudaGraphDestroy(g);
      }
      if (!ok) {
        cudaGetLastError();
        graph = nullptr;
        m.graph_failed = true;
        std::cerr << "F7Pipeline: CUDA graph capture failed (" << err << "); launching the stages one by one" << std::endl;
        gpu();
      }
    }
    if (graph) Check(cudaGraphLaunch(graph, st), "cudaGraphLaunch");
  }
  ++m.runs;
  Check(cudaStreamSynchronize(st), "stream sync");
  const auto t1 = Clock::now();
  if (staged) T.download_ms = Ms(tp, t1);
  T.total_ms = Ms(t0, t1);
  T.broken = static_cast<double>(std::count(m.h_bad, m.h_bad + m.n_bad, 1)) / m.n_bad;
  return Output{m.h_q, m.h_ok, m.h_tr};
}

int F7Pipeline::image_channels() const { return impl_->direct ? 4 : 3; }

void F7Pipeline::EnableGpuPieces(const RigCalib& rig, const std::array<cv::Mat, 4>& keep) {
  Impl& m = *impl_;
  if (m.direct) return EnableDirect(rig, keep);
  const int W = rig.cam[0].width, H = rig.cam[0].height;
  for (int k = 1; k < 4; ++k)
    if (rig.cam[k].width != W || rig.cam[k].height != H) throw std::runtime_error("GPU preprocessing: the four cameras must have the same resolution");
  const size_t np = static_cast<size_t>(f7::kPieceH) * f7::kPieceW;
  std::vector<float> mx(4 * np), my(4 * np);
  std::vector<uint8_t> ok(4 * np);
  for (int k = 0; k < 4; ++k) {
    cv::Mat kc;
    if (!keep[k].empty()) {
      if (keep[k].cols != W || keep[k].rows != H || keep[k].type() != CV_8UC1)
        throw std::runtime_error("body mask of camera " + std::to_string(k) + " must be 8-bit, " + std::to_string(W) + " x " + std::to_string(H));
      kc = keep[k].isContinuous() ? keep[k] : keep[k].clone();
    }
    const PieceTable t = BuildPieceTable(rig.cam[k], kc.empty() ? nullptr : kc.data);
    std::copy(t.map_x.begin(), t.map_x.end(), mx.begin() + k * np);
    std::copy(t.map_y.begin(), t.map_y.end(), my.begin() + k * np);
    std::copy(t.ok.begin(), t.ok.end(), ok.begin() + k * np);
  }
  // the part of each fisheye image the resampling reads (its bilinear neighbours included), with OpenCV's 1/32-px rounding as fp_make_table
  for (int k = 0; k < 4; ++k) {
    int x0 = W, x1 = -1, y0 = H, y1 = -1;
    for (size_t i = 0; i < np; ++i) {
      if (!ok[k * np + i]) continue;
      const int sx = static_cast<int>(std::nearbyint(mx[k * np + i] * 32.f)) >> 5, sy = static_cast<int>(std::nearbyint(my[k * np + i] * 32.f)) >> 5;
      if (sx < 0 || sy < 0 || sx + 1 >= W || sy + 1 >= H) continue;
      x0 = std::min(x0, sx); x1 = std::max(x1, sx + 1); y0 = std::min(y0, sy); y1 = std::max(y1, sy + 1);
    }
    if (x1 < 0 || std::getenv("F7_FULL_BLUR")) { x0 = 0; x1 = W - 1; y0 = 0; y1 = H - 1; }  // F7_FULL_BLUR: debugging / checks
    m.blur_box[4 * k] = x0; m.blur_box[4 * k + 1] = x1; m.blur_box[4 * k + 2] = y0; m.blur_box[4 * k + 3] = y1;
  }
  const size_t ni = static_cast<size_t>(4) * H * W;
  m.Alloc("images", ni * 3);
  m.Alloc("blurred", ni * 4);
  // compact per-pixel table of the resampling (top-left neighbour offset, 1/32-px fractions), from the float maps
  void *dmx = nullptr, *dmy = nullptr, *dok = nullptr;
  Check(cudaMalloc(&dmx, 4 * np * 4), "cudaMalloc");
  Check(cudaMalloc(&dmy, 4 * np * 4), "cudaMalloc");
  Check(cudaMalloc(&dok, 4 * np), "cudaMalloc");
  Check(cudaMemcpy(dmx, mx.data(), 4 * np * 4, cudaMemcpyHostToDevice), "map_x upload");
  Check(cudaMemcpy(dmy, my.data(), 4 * np * 4, cudaMemcpyHostToDevice), "map_y upload");
  Check(cudaMemcpy(dok, ok.data(), 4 * np, cudaMemcpyHostToDevice), "ok upload");
  const int tab_err = fp_make_table(static_cast<const float*>(dmx), static_cast<const float*>(dmy), static_cast<const uint8_t*>(dok),
                                    static_cast<int>(4 * np), H, W, m.Alloc("pix_off", 4 * np * 4), m.Alloc("pix_frac", 4 * np * 2));
  cudaFree(dmx);
  cudaFree(dmy);
  cudaFree(dok);
  if (tab_err != 0) throw std::runtime_error(std::string("fp_make_table: ") + fp_last_error());
  if (fp_set_blur(f7::kPieceBlurSigma) != 0) throw std::runtime_error(std::string("fp_set_blur: ") + fp_last_error());
  m.img_w = W;
  m.img_h = H;
  m.gpu_pieces = true;
  int dev = 0, integ = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
  m.integrated = integ != 0;
  double area = 0;
  for (int k = 0; k < 4; ++k)
    area += static_cast<double>(m.blur_box[4 * k + 1] - m.blur_box[4 * k] + 1) * (m.blur_box[4 * k + 3] - m.blur_box[4 * k + 2] + 1) / (4.0 * W * H);
  char buf[96];
  std::snprintf(buf, sizeof buf, " (blur over %.0f %% of the image area)", 100 * area);
  m.description += ", GPU preprocessing of " + std::to_string(W) + "x" + std::to_string(H) + " images" + buf;
}

const std::vector<uint8_t>& F7Pipeline::ReadBlocks(int cam) const {
  if (!impl_->direct || !impl_->gpu_pieces) throw std::runtime_error("ReadBlocks: the direct form with its tables only");
  return impl_->read_blocks.at(cam);
}

std::string F7Pipeline::CheckReadBlocks(uint8_t* images) {
  Impl& m = *impl_;
  const int W = m.img_w, H = m.img_h;
  uint32_t seed = 1;
  auto noise = [&](bool everywhere) {
    for (int k = 0; k < 4; ++k) {
      const std::vector<uint8_t>& read = ReadBlocks(k);
      for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
          seed = seed * 1664525u + 1013904223u;
          const uint32_t v = seed ^ (seed >> 15);
          if (everywhere || !read[static_cast<size_t>(y / 16) * ((W + 15) / 16) + x / 16]) std::memcpy(images + ((static_cast<size_t>(k) * H + y) * W + x) * 4, &v, 4);
        }
    }
  };
  auto forget = [&] {   // the second look's place comes from the set before: both runs without one, and none from the noise for the first real set
    if (m.pairs != 5) return;
    std::fill(m.h_rows, m.h_rows + static_cast<size_t>(4) * m.gd.RH * 8, 0.f);
    m.h_place[0] = m.h_place[2] = 0;
    m.h_place[1] = m.gd.RH / 2;
  };
  std::vector<uint8_t> in[2], grey[2];
  for (int run = 0; run < 2; ++run) {
    noise(run == 0);
    forget();
    RunImages(images, true);
    Debug("lr", &in[run]);
    if (m.ref256) Debug("grey", &grey[run]);
  }
  forget();
  std::memset(images, 0, static_cast<size_t>(4) * H * W * 4);
  return in[0] == in[1] && grey[0] == grey[1] ? "" : "the network's input reads more of the images than their tables say";
}

int F7Pipeline::image_width() const { return impl_->img_w; }
int F7Pipeline::image_height() const { return impl_->img_h; }

uint8_t* F7Pipeline::AllocImages() {
  if (!impl_->gpu_pieces) throw std::runtime_error("AllocImages: call EnableGpuPieces first");
  Impl& m = *impl_;
  if (m.spare_images) return std::exchange(m.spare_images, nullptr);
  const size_t bytes = static_cast<size_t>(4) * m.img_h * m.img_w * (m.direct ? 4 : 3);
  if (m.direct) {   // BGRA, read by textures (in place on a Jetson, else from the uploaded copy)
    void *h = nullptr, *d = nullptr;
    Check(cudaHostAlloc(&h, bytes, cudaHostAllocMapped), "cudaHostAlloc");
    std::memset(h, 0, bytes);
    m.pinned.push_back(h);
    if (m.integrated) Check(cudaHostGetDevicePointer(&d, h, 0), "cudaHostGetDevicePointer");
    else d = m.D("images");
    std::array<unsigned long long, 4> t{};
    for (int k = 0; k < 4; ++k) {
      t[k] = ds_make_texture(static_cast<const char*>(d) + static_cast<size_t>(k) * m.img_h * m.img_w * 4, m.img_w, m.img_h, m.img_w * 4);
      if (!t[k]) throw std::runtime_error("no texture for camera images of " + std::to_string(m.img_w) + " x " + std::to_string(m.img_h) + " pixels (" + ds_last_error() + "): the fast engine needs a width that is a multiple of 8, and width x height a multiple of 128");
    }
    m.tex[h] = t;
    return static_cast<uint8_t*>(h);
  }
  if (!m.integrated) return static_cast<uint8_t*>(m.Pinned(bytes));
  void* h = nullptr;
  void* d = nullptr;
  Check(cudaHostAlloc(&h, bytes, cudaHostAllocMapped), "cudaHostAlloc");
  m.pinned.push_back(h);
  Check(cudaHostGetDevicePointer(&d, h, 0), "cudaHostGetDevicePointer");
  m.mapped[h] = d;
  return static_cast<uint8_t*>(h);
}

F7Pipeline::Output F7Pipeline::Run(const uint8_t* pieces, F7Timing* timing) {
  if (impl_->direct) throw std::runtime_error("direct: camera images only (RunImages), no pre-made pieces");
  return RunAny(pieces, false, true, timing);
}

void F7Pipeline::SetRig(const float rig[16]) {
  Impl& m = *impl_;
  if (m.direct) throw std::runtime_error("direct: the rig is fixed (SetRig is for the piece chain)");
  if (!m.h_rig) m.h_rig = static_cast<float*>(m.Pinned(16 * sizeof(float)));
  Check(cudaStreamSynchronize(m.stream), "SetRig sync");  // the staging buffer may still feed the previous copy
  std::memcpy(m.h_rig, rig, 16 * sizeof(float));
  // same device buffer as the constructor's upload: sph_geometry (in the captured graph too) reads it at every Run
  Check(cudaMemcpyAsync(m.D("rig"), m.h_rig, 16 * sizeof(float), cudaMemcpyHostToDevice, m.stream), "rig upload");
}

F7Pipeline::Output F7Pipeline::RunImages(const uint8_t* images, bool bgr, F7Timing* timing) {
  if (!impl_->gpu_pieces) throw std::runtime_error("RunImages: call EnableGpuPieces first");
  if (impl_->direct) return RunDirect(images, timing);
  return RunAny(images, true, bgr, timing);
}

F7Pipeline::Output F7Pipeline::RunAny(const uint8_t* host, bool images, bool bgr, F7Timing* timing) {
  Impl& m = *impl_;
  cudaStream_t st = m.stream;
  const bool staged = m.opt.stage_timing && timing;
  auto t0 = Clock::now(), tp = t0;
  auto mark = [&](double* slot) {
    if (!staged) return;
    Check(cudaStreamSynchronize(st), "stage sync");
    const auto t = Clock::now();
    *slot = Ms(tp, t);
    tp = t;
  };
  F7Timing local;
  F7Timing& T = timing ? *timing : local;
  T = F7Timing();

  // everything between the upload and the download: (GPU preprocessing,) rectification of the 4 pairs straight into the engine's input
  // buffer (validity masks on the fine grid, pooled to the output grid), engine, head, warp, merge
  // images: read in place when the GPU shares the host memory (Jetson), else uploaded first
  const void* src = nullptr;
  if (images) {
    auto it = m.integrated ? m.mapped.find(host) : m.mapped.end();
    src = it != m.mapped.end() ? it->second : m.D("images");
  }
  auto gpu = [&](bool marks) {
    if (images) {
      if (fp_blur_box(src, m.D("blurred"), 4, m.img_h, m.img_w, m.blur_box.data(), st) != 0)
        throw std::runtime_error(std::string("fp_blur: ") + fp_last_error());
      if (fp_remap(m.D("blurred"), 4, m.img_h, m.img_w, m.D("pix_off"), m.D("pix_frac"), f7::kPieceH * f7::kPieceW, bgr ? 1 : 0, m.D("pieces"),
                   st) != 0)
        throw std::runtime_error(std::string("fp_remap: ") + fp_last_error());
      if (marks) mark(&T.pieces_ms);
    }
    if (m.hxon) {   // the engine's input at finer columns; the pipeline's own fine pair for the masks and the refinement stage
      SphCheck(sph_rectify_tex_s2d(m.hfx, m.D("rig"), m.D("pieces"), m.D("lr"), m.D("vlx_fine"), m.D("vrx_fine"), st), "sph_rectify_tex_s2d (fine columns)");
      SphCheck(sph_rectify_tex_s2d(m.hf, m.D("rig"), m.D("pieces"), m.D("lr_std"), m.D("vl_fine"), m.D("vr_fine"), st), "sph_rectify_tex_s2d");
    } else {
      SphCheck(sph_rectify_tex_s2d(m.hf, m.D("rig"), m.D("pieces"), m.D("lr"), m.D("vl_fine"), m.D("vr_fine"), st), "sph_rectify_tex_s2d");
    }
    SphCheck(sph_geometry(m.h, m.D("rig"), st), "sph_geometry");
    SphCheck(sph_minpool2(m.D("vl_fine"), m.D("vl"), 4, m.g.RH, m.g.RW, st), "sph_minpool2");
    SphCheck(sph_minpool2(m.D("vr_fine"), m.D("vr"), 4, m.g.RH, m.g.RW, st), "sph_minpool2");
    if (marks) mark(&T.rectify_ms);
    if (!m.context->enqueueV3(st)) throw std::runtime_error("TensorRT: enqueueV3 failed");
    if (marks) mark(&T.engine_ms);
    const size_t db = static_cast<size_t>(4) * m.g.RH * m.g.RW * 4;
    auto dbg = [&](const char* name, const void* src, size_t bytes, size_t off) {
      Check(cudaMemcpyAsync(static_cast<char*>(m.D(name)) + off, src, bytes, cudaMemcpyDeviceToDevice, st), "debug copy");
    };
    if (m.side) {   // round 34, refinement 4: side-mass head, dense protection detector, side choice
      if (sc_head(m.side, m.D("logit"), m.D("x3"), m.D("vl"), m.opt.disp_offset, m.D("disp"), m.D("occ"), m.D("conf"), st) != 0)
        throw std::runtime_error(std::string("sc_head: ") + sc_last_error());
      if (marks) mark(&T.head_ms);
      if (m.opt.refine4_debug) { dbg("r4_c5", m.D("disp"), db, 0); dbg("r4_c5", m.D("occ"), db, db); dbg("r4_c5", m.D("conf"), db, 2 * db); }
      {   // the protection detector on its own stream while the side choice's inputs are computed (an error still joins: graph capture)
        struct Join {
          cudaStream_t a, b;
          cudaEvent_t ev;
          bool on = false;
          ~Join() { if (on) { cudaEventRecord(ev, b); cudaStreamWaitEvent(a, ev, 0); } }
        } jn{st, m.side_st, m.side_join};
        Check(cudaEventRecord(m.side_fork, st), "side fork");
        Check(cudaStreamWaitEvent(m.side_st, m.side_fork, 0), "side fork");
        jn.on = true;
        if (frf_detect(m.refine, m.D("lr"), m.D("vl"), m.D("vr"), m.D("disp"), m.D("occ"), m.D("conf"), sc_detector_tiles(m.side), m.side_st) != 0)
          throw std::runtime_error(std::string("frf_detect: ") + frf_last_error());
        if (sc_features(m.side, m.D("logit"), m.D("x3"), m.D("lr"), m.D("vr"), m.D("vr_fine"), st) != 0)
          throw std::runtime_error(std::string("sc_features: ") + sc_last_error());
        jn.on = false;
        Check(cudaEventRecord(m.side_join, m.side_st), "side join");
        Check(cudaStreamWaitEvent(st, m.side_join, 0), "side join");
      }
      if (sc_decide(m.side, frf_protect_mask(m.refine), m.opt.disp_offset, m.D("disp"), m.D("occ"), m.D("conf"), st) != 0)
        throw std::runtime_error(std::string("sc_decide: ") + sc_last_error());
      if (m.opt.refine4_debug) {
        dbg("r4_mask", frf_protect_mask(m.refine), db / 4, 0);
        dbg("r4_side", m.D("disp"), db, 0); dbg("r4_side", m.D("occ"), db, db); dbg("r4_side", m.D("conf"), db, 2 * db);
        dbg("r4_code", sc_debug(m.side, "code", nullptr), db / 4, 0);
        if (m.opt.side_features) {
          size_t fb = 0;
          const void* fp = sc_debug(m.side, "feat", &fb);
          dbg("r4_feat", fp, fb, 0);
        }
      }
      if (marks) mark(&T.side_ms);
    } else if (m.hxon) {   // the head on the fine-column grid, then back to the pipeline's grid: the nearest trusted fine column per pixel
      SphCheck(sph_d2s(m.hx, m.D("logit"), m.D("x3"), m.opt.gate_ratio, m.opt.gate_diff, m.opt.gate_live, m.opt.gate ? 1 : 0, m.D("dispx"), m.D("occx"),
                       m.D("confx"), st), "sph_d2s (fine columns)");
      if (hx_pool(4, m.g.RH, m.g.RW, m.gx.RW, static_cast<float>(m.g.rpxr), static_cast<float>(m.gx.rpxr), 0.7f, static_cast<const float*>(m.D("dispx")),
                  static_cast<const float*>(m.D("occx")), static_cast<const float*>(m.D("confx")), static_cast<float*>(m.D("disp")), static_cast<float*>(m.D("occ")),
                  static_cast<float*>(m.D("conf")), static_cast<unsigned char*>(m.D("vl")), st) != 0)
        throw std::runtime_error(hx_pool_error());
      if (marks) mark(&T.head_ms);
    } else {
      SphCheck(sph_d2s(m.h, m.D("logit"), m.D("x3"), m.opt.gate_ratio, m.opt.gate_diff, m.opt.gate_live, m.opt.gate ? 1 : 0, m.D("disp"), m.D("occ"),
                       m.D("conf"), st), "sph_d2s");
      if (marks) mark(&T.head_ms);
    }
    if (m.refine) {  // fine refinement of disp in place (between the head and the warp's row snap)
      if (m.opt.refine_debug) Check(cudaMemcpyAsync(m.D("disp_net"), m.D("disp"), db, cudaMemcpyDeviceToDevice, st), "debug copy");
      if (m.bstop) Check(cudaMemcpyAsync(m.D("disp_b"), m.D("disp"), db, cudaMemcpyDeviceToDevice, st), "band-stop input copy");
      void* lr_fine = m.hxon ? m.D("lr_std") : m.D("lr");   // the stage's fine pair: the pipeline's own grid
      if (frf_run(m.refine, lr_fine, m.D("vl"), m.D("vr"), m.D("disp"), m.D("occ"), m.D("conf"), st) != 0)
        throw std::runtime_error(std::string("frf_run: ") + frf_last_error());
      if (m.refine2 && frf_run(m.refine2, lr_fine, m.D("vl"), m.D("vr"), m.D("disp"), m.D("occ"), m.D("conf"), st) != 0)   // R28 cascade
        throw std::runtime_error(std::string("frf_run (second stage): ") + frf_last_error());
      if (m.opt.refine4_debug && m.side) dbg("r4_stage", m.D("disp"), db, 0);
      if (m.opt.pass2_tau > 0.f &&   // round 34, refinement 4: the second, network-free smoothing pass on the stage's output
          frf_smooth_pass(m.refine, m.opt.pass2_tau, m.opt.pass2_sigma, 2, m.D("vl"), m.D("disp"), st) != 0)
        throw std::runtime_error(std::string("frf_smooth_pass: ") + frf_last_error());
      if (m.opt.refine4_debug && m.side) dbg("r4_pass2", m.D("disp"), db, 0);
      if (m.bstop && bs_run(m.bstop, static_cast<const float*>(m.D("disp_b")), static_cast<const unsigned char*>(m.D("vl")),
                            static_cast<float*>(m.D("disp")), st) != 0)   // round 34, refinement 4: band-stop of the correction
        throw std::runtime_error(std::string("bs_run: ") + bs_last_error());
      if (m.opt.refine4_debug && m.side) dbg("r4_bs", m.D("disp"), db, 0);
      if (m.opt.refine_debug) Check(cudaMemcpyAsync(m.D("disp_ref"), m.D("disp"), db, cudaMemcpyDeviceToDevice, st), "debug copy");
      if (marks) mark(&T.refine_ms);
    }
    SphCheck(sph_warp(m.h, m.D("disp"), m.D("vl"), m.D("dr"), m.D("wr"), st), "sph_warp");
    if (marks) mark(&T.warp_ms);
    if (m.seg) {   // round 34, refinement 4: the same-surface window lookup (blend rule)
      if (!m.opt.blend) throw std::runtime_error("seg_ratio (refinement 4) needs the blend merge");
      SphCheck(sph_fuse_seg(m.h, m.D("disp"), m.D("dr"), m.D("vl"), m.D("vr"), m.D("wr"), m.D("occ"), m.D("conf"), m.D("q"), m.D("ok"), m.D("tr"),
                            m.opt.seg_ratio, m.opt.fill_radius, m.D("seg_ws"), st), "sph_fuse_seg");
    } else {
      SphCheck(sph_fuse2(m.h, m.D("disp"), m.D("dr"), m.D("vl"), m.D("vr"), m.D("wr"), m.D("occ"), m.D("conf"), m.D("q"), m.D("ok"), m.D("tr"),
                         m.opt.blend ? 1 : 0, m.opt.fill_radius, st), "sph_fuse2");
    }
    if (marks) mark(&T.merge_ms);
  };

  if (images) {
    if (src == m.D("images"))
      Check(cudaMemcpyAsync(m.D("images"), host, static_cast<size_t>(4) * m.img_h * m.img_w * 3, cudaMemcpyHostToDevice, st), "images upload");
  } else
    Check(cudaMemcpyAsync(m.D("pieces"), host, 4 * PiecePreprocessor::PieceBytes(), cudaMemcpyHostToDevice, st), "pieces upload");
  mark(&T.upload_ms);
  // The first set runs stage by stage (it also creates the texture objects of the rectification); from the second set on, the stages
  // are captured once into a CUDA graph and replayed. A failed capture falls back to launching the stages one by one.
  // one graph per input buffer and channel order (both are baked into the captured kernels)
  cudaGraphExec_t& graph = images ? m.graphs_img[std::make_pair(src, bgr)] : m.graph;
  if (staged || !m.opt.cuda_graph || m.graph_failed || m.runs == 0) {
    gpu(staged);
  } else {
    if (!graph) {
      cudaGraph_t g = nullptr;
      bool ok = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
      std::string err;
      if (ok) {
        try {
          gpu(false);
        } catch (const std::exception& e) {
          err = e.what();
          ok = false;
        }
        const cudaError_t e2 = cudaStreamEndCapture(st, &g);
        ok = ok && e2 == cudaSuccess && g != nullptr && cudaGraphInstantiate(&graph, g, 0) == cudaSuccess;
        if (g) cudaGraphDestroy(g);
      }
      if (!ok) {
        cudaGetLastError();
        graph = nullptr;
        m.graph_failed = true;
        std::cerr << "F7Pipeline: CUDA graph capture failed (" << err << "); launching the stages one by one" << std::endl;
        gpu(false);
      }
    }
    if (graph) Check(cudaGraphLaunch(graph, st), "cudaGraphLaunch");
  }
  ++m.runs;
  const size_t nw = static_cast<size_t>(kWinPixels);
  Check(cudaMemcpyAsync(m.h_q, m.D("q"), nw * 4, cudaMemcpyDeviceToHost, st), "q download");
  Check(cudaMemcpyAsync(m.h_ok, m.D("ok"), nw, cudaMemcpyDeviceToHost, st), "state download");
  Check(cudaMemcpyAsync(m.h_tr, m.D("tr"), nw * 4, cudaMemcpyDeviceToHost, st), "trust download");
  Check(cudaStreamSynchronize(st), "stream sync");
  const auto t1 = Clock::now();
  if (staged) T.download_ms = Ms(tp, t1);
  T.total_ms = Ms(t0, t1);
  return Output{m.h_q, m.h_ok, m.h_tr};
}

bool F7Pipeline::Probabilities() const { return impl_->two; }

bool F7Pipeline::UsesCudaGraph() const {
  for (const auto& kv : impl_->graphs_img)
    if (kv.second) return true;
  return impl_->graph != nullptr;
}

bool F7Pipeline::Debug(const std::string& name, std::vector<uint8_t>* bytes) {
  Impl& m = *impl_;
  auto it = m.dev.find(name);
  if (it == m.dev.end()) return false;
  bytes->resize(it->second.second);
  Check(cudaStreamSynchronize(m.stream), "sync");
  Check(cudaMemcpy(bytes->data(), it->second.first, it->second.second, cudaMemcpyDeviceToHost), "debug download");
  return true;
}

// ======================================================================================================= CloudBuilder ==
CloudBuilder::CloudBuilder(const RigCalib& rig) {
  for (int k = 0; k < 4; ++k) {
    rays_[k].resize(static_cast<size_t>(f7::kWinH) * f7::kWinW * 3);
    for (int r = 0; r < f7::kWinH; ++r)
      for (int c = 0; c < f7::kWinW; ++c) WindowRay(rig.cam[k], r, c, &rays_[k][(static_cast<size_t>(r) * f7::kWinW + c) * 3]);
    for (int i = 0; i < 3; ++i) centre_[k][i] = static_cast<float>(rig.cam[k].C[i]);
  }
}

// Round 36, the safe cloud: per pixel of window k that has a value but no trust, the value a safe point takes (0 = none).
//   continue rule: the nearest of the CONTINUATIONS of the trusted surfaces around the pixel: along each of 8 window directions the
//   first trusted pixel within R steps, continued linearly back to the pixel with its slope to the trusted pixel 3 steps behind it
//   (a plane is linear in q along a window direction), kept within +-15 % of that first pixel; the largest of the up to 8 values.
//   max rule (test only): the largest trusted q in the square window, as it is.
namespace {
constexpr int kEdge = 4;                                                       // zeros around the trusted values: 1 step, and 3 behind it
constexpr int kLine = f7::kWinW + 2 * kEdge;

inline float Continued(float d1, float rise, float steps) {                    // rise: from the first trusted pixel to the one 3 steps behind it
  return std::min(std::max(d1 - rise / 3.f * steps, 0.85f * d1), 1.15f * d1);
}

// What the pixels of a row see along one direction: the first trusted value (0 = none within the radius), the rise behind it and the steps to it.
// The neighbour in that direction is the first one itself, or the pixel sees what the neighbour sees, one step further: one sweep over the
// rows finds it for every pixel, without a search.
struct Seen {
  float v[kLine] = {}, rise[kLine] = {}, steps[kLine] = {};
};
// near, behind: the trusted values of the neighbour's row and of the row 3 behind it; dx: the neighbour's column; from: what that row sees
void See(const float* near, const float* behind, int dx, const Seen& from, float radius, Seen* to) {
  static_assert(f7::kWinW % 4 == 0, "a window row is handled 4 pixels at a time");
#if CV_SIMD128
  const cv::v_float32x4 zero = cv::v_setzero_f32(), one = cv::v_setall_f32(1.f), most = cv::v_setall_f32(radius);
  for (int c = 0; c < f7::kWinW; c += 4) {
    const cv::v_float32x4 d1 = cv::v_load(near + c + dx), d2 = cv::v_load(behind + c + 4 * dx), further = cv::v_load(from.steps + kEdge + c + dx) + one, first = d1 > zero;
    cv::v_store(to->v + kEdge + c, cv::v_select(first, d1, cv::v_load(from.v + kEdge + c + dx) & (further <= most)));
    cv::v_store(to->rise + kEdge + c, cv::v_select(first, (d2 - d1) & (d2 > zero), cv::v_load(from.rise + kEdge + c + dx)));
    cv::v_store(to->steps + kEdge + c, cv::v_select(first, one, further));
  }
#else
  for (int c = 0; c < f7::kWinW; ++c) {
    const float d1 = near[c + dx], d2 = behind[c + 4 * dx], further = from.steps[kEdge + c + dx] + 1.f;
    to->v[kEdge + c] = d1 > 0.f ? d1 : further <= radius ? from.v[kEdge + c + dx] : 0.f;
    to->rise[kEdge + c] = d1 > 0.f ? (d2 > 0.f ? d2 - d1 : 0.f) : from.rise[kEdge + c + dx];
    to->steps[kEdge + c] = d1 > 0.f ? 1.f : further;
  }
#endif
}

// The nearest continuation that the pixels of a row see in three directions, for those with a value but no trust. false: the row has none of them
bool Nearest(const uint8_t* st, const float* t, const std::array<Seen, 3>& seen, float* best) {
  bool any = false;
#if CV_SIMD128
  const cv::v_float32x4 zero = cv::v_setzero_f32(), three = cv::v_setall_f32(3.f), lo = cv::v_setall_f32(0.85f), hi = cv::v_setall_f32(1.15f);
  for (int c = 0; c < f7::kWinW; c += 4) {
    const cv::v_float32x4 wanted = cv::v_reinterpret_as_f32(cv::v_reinterpret_as_s32(cv::v_load_expand_q(st + c)) != cv::v_setzero_s32()) & (cv::v_load(t + c) <= zero);
    if (!cv::v_check_any(wanted)) continue;
    any = true;
    cv::v_float32x4 b = cv::v_load(best + c);
    for (const Seen& s : seen) {                                               // Continued(), fused where the compiler fuses it as well
      const cv::v_float32x4 d1 = cv::v_load(s.v + kEdge + c), slope = cv::v_load(s.rise + kEdge + c) / three;
      b = cv::v_max(b, cv::v_min(cv::v_max(cv::v_fma(zero - slope, cv::v_load(s.steps + kEdge + c), d1), lo * d1), hi * d1) & wanted);
    }
    cv::v_store(best + c, b);
  }
#else
  for (int c = 0; c < f7::kWinW; ++c) {
    if (st[c] == 0 || t[c] > 0.f) continue;
    any = true;
    for (const Seen& s : seen)
      if (s.v[kEdge + c] > 0.f) best[c] = std::max(best[c], Continued(s.v[kEdge + c], s.rise[kEdge + c], s.steps[kEdge + c]));
  }
#endif
  return any;
}
}  // namespace

void CloudBuilder::ComputeSafe(int k, const F7Pipeline::Output& out, const CloudOptions& opt) const {
  const int H = f7::kWinH, W = f7::kWinW, R = opt.safe_fill_radius;
  const size_t base = static_cast<size_t>(k) * H * W, n = static_cast<size_t>(H) * W;
  const float K = static_cast<float>(f7::kK), qlo = K / opt.range_max, qhi = K / opt.range_min, least = opt.trust_min;
  std::vector<float>& trusted = trusted_[k];                                   // the trusted values (0 elsewhere), with a border of zeros
  std::vector<float>& safe = safe_[k];
  trusted.resize(static_cast<size_t>(H + 2 * kEdge) * kLine, 0.f);
  if (opt.sure_rule) {  // safe_ holds the pixels' points, front_ their stops
    SureRule p = opt.sure;
    p.hole = std::min(R, 40);
    p.around = std::min(p.around, R);
    safe.resize(n);
    front_[k].resize(n);
    use_[k].resize(n);
    SureOrSafe(H, W, K, out.q + base, out.state + base, out.trust + base, p, qlo, qhi, work_[k].data(), safe.data(), front_[k].data(), use_[k].data(), &work_[k][2], &from_[k]);
    return;
  }
  if (opt.own_rule) {   // safe_ holds the value of every point (own reading or safe value), use_ which of them it is
    OwnRule p = opt.rule;
    p.surface = p.base = p.solid = opt.trust_min;
    p.radius = static_cast<float>(R);
    for (int j = 0; j < 4; ++j) p.solid = std::max(p.solid, std::max(p.apart[j], std::max(p.agree_near[j], p.agree_far[j])));
    safe.resize(n);
    use_[k].resize(n);
    if (opt.front_stops) front_[k].resize(n);
    OwnOrFill(H, W, K, out.q + base, out.state + base, out.trust + base, p, qlo, qhi, &around_[k], safe.data(), use_[k].data(), opt.front_stops ? front_[k].data() : nullptr);
    return;
  }
  safe.assign(n, 0.f);
  auto line = [&](int r) { return trusted.data() + static_cast<size_t>(r + kEdge) * kLine + kEdge; };
  for (int r = 0; r < H; ++r) {
    const float *q = out.q + base + static_cast<size_t>(r) * W, *tr = out.trust + base + static_cast<size_t>(r) * W;
    const uint8_t* st = out.state + base + static_cast<size_t>(r) * W;
    float* t = line(r);
    for (int c = 0; c < W; ++c) t[c] = (st[c] == 1) & (tr[c] >= least) & (q[c] >= qlo) & (q[c] <= qhi) ? q[c] : 0.f;
  }
  if (opt.safe_fill_continue) {
    const float radius = static_cast<float>(R);
    std::array<Seen, 3> seen[2];                                               // of the row before and of this one, for dx = -1, 0, 1
    for (int dy = -1; dy <= 1; dy += 2) {                                      // the directions up, then the ones down
      for (auto& a : seen)
        for (Seen& b : a) b = Seen();
      for (int i = 0; i < H; ++i) {
        const int r = dy < 0 ? i : H - 1 - i;
        const uint8_t* st = out.state + base + static_cast<size_t>(r) * W;
        const float* t = line(r);
        float* best = safe.data() + static_cast<size_t>(r) * W;
        const std::array<Seen, 3>& from = seen[i & 1];
        std::array<Seen, 3>& to = seen[1 - (i & 1)];
        const float *next = line(r + dy), *behind = line(r + 4 * dy);          // (3 behind the neighbour)
        for (int d = 0; d < 3; ++d) See(next, behind, d - 1, from[d], radius, &to[d]);
        if (!Nearest(st, t, to, best) || dy > 0) continue;
        for (int dx = -1; dx <= 1; dx += 2) {                                  // along the row
          int at = -1;
          for (int j = 0; j < W; ++j) {
            const int c = dx < 0 ? j : W - 1 - j;
            if (t[c] > 0.f) at = c;
            else if (st[c] != 0 && at >= 0 && std::abs(at - c) <= R) best[c] = std::max(best[c], Continued(t[at], t[at + 3 * dx] > 0.f ? t[at + 3 * dx] - t[at] : 0.f, static_cast<float>(std::abs(at - c))));
          }
        }
      }
    }
  } else {   // a separable sliding maximum
    std::vector<float> tmp(n, 0.f), column(static_cast<size_t>(H));
    for (int r = 0; r < H; ++r) {
      const float* src = line(r);
      for (int c = 0; c < W; ++c) {
        float m = 0.f;
        for (int j = std::max(0, c - R); j <= std::min(W - 1, c + R); ++j) m = std::max(m, src[j]);
        tmp[static_cast<size_t>(r) * W + c] = m;
      }
    }
    for (int c = 0; c < W; ++c) {
      for (int r = 0; r < H; ++r) {
        float m = 0.f;
        for (int j = std::max(0, r - R); j <= std::min(H - 1, r + R); ++j) m = std::max(m, tmp[static_cast<size_t>(j) * W + c]);
        column[r] = m;
      }
      for (int r = 0; r < H; ++r) safe[static_cast<size_t>(r) * W + c] = column[r];
    }
  }
}

bool CloudBuilder::CellTaken(float x, float y, float z, float cell) const {
  const float rx = 6.f, rz = 3.f;
  if (!(std::fabs(x) < rx && std::fabs(y) < rx && std::fabs(z) < rz)) return false;   // outside the box: every point stays
  const size_t nx = static_cast<size_t>(2 * rx / cell) + 1, nz = static_cast<size_t>(2 * rz / cell) + 1;
  if (cell_.size() != nx * nx * nz) { cell_.assign(nx * nx * nz, 0); cell_list_.clear(); }
  const size_t i = (static_cast<size_t>((x + rx) / cell) * nx + static_cast<size_t>((y + rx) / cell)) * nz + static_cast<size_t>((z + rz) / cell);
  if (cell_[i]) return true;
  cell_[i] = 1;
  cell_list_.push_back(i);
  return false;
}

void CloudBuilder::EmptyCells() const {
  for (size_t i : cell_list_) cell_[i] = 0;
  cell_list_.clear();
}

void CloudBuilder::PrepareSafe(const F7Pipeline::Output& out, const CloudOptions& opt) const {
  if (opt.safe_fill_radius <= 0) return;
  EmptyCells();                                                               // a new set
  std::array<std::future<void>, 3> f;                                         // (no thread to be had: get() computes the window in this one)
  for (int k = 1; k < 4; ++k) f[k - 1] = std::async(std::launch::async | std::launch::deferred, [&, k] { ComputeSafe(k, out, opt); });
  ComputeSafe(0, out, opt);
  for (auto& j : f) j.get();
  for (bool& b : safe_ready_) b = true;
}

size_t CloudBuilder::Append(int k, const F7Pipeline::Output& out, const CloudOptions& opt, std::vector<float>* xyz, std::vector<float>* safe_xyz) const {
  const size_t before = xyz->size(), before_safe = safe_xyz ? safe_xyz->size() : 0, most = 3 * kMost;
  xyz->resize(before + most);
  if (safe_xyz) safe_xyz->resize(before_safe + most);
  if (opt.safe_fill_radius > 0 && !safe_ready_[k]) { EmptyCells(); ComputeSafe(k, out, opt); }   // not prepared for this set: this window alone
  safe_ready_[k] = false;                                                      // one set, one use
  size_t n = Points(k, out, opt, xyz->data() + before, safe_xyz ? safe_xyz->data() + before_safe : nullptr);
  ThinWindow(k, opt, xyz->data() + before, safe_xyz ? safe_xyz->data() + before_safe : nullptr, &n);
  xyz->resize(before + 3 * n);
  if (safe_xyz) safe_xyz->resize(before_safe + 3 * last_safe_[k]);
  return n;
}

size_t CloudBuilder::Window(int k, const F7Pipeline::Output& out, const CloudOptions& opt, float* xyz, float* safe_xyz, size_t* safe_points) const {
  if (opt.safe_fill_radius > 0) ComputeSafe(k, out, opt);
  const size_t n = Points(k, out, opt, xyz, safe_xyz);
  if (safe_points) *safe_points = last_safe_[k];
  return n;
}

void CloudBuilder::ThinWindow(int k, const CloudOptions& opt, float* xyz, float* safe_xyz, size_t* points) const {
  std::vector<Sparse>& s = sparse_[k];
  size_t gone = 0;
  for (size_t j = 0; j < s.size(); ++j) {
    const float* p = xyz + 3 * static_cast<size_t>(s[j].at);
    if (CellTaken(p[0], p[1], p[2], opt.sparse_cell)) s[gone++] = s[j];
  }
  auto close = [&](float* p, size_t n, uint32_t Sparse::*at) {                 // moves up what lies between two that go
    for (size_t g = 0; g < gone; ++g) {
      const size_t from = static_cast<size_t>(s[g].*at) + 1, to = g + 1 < gone ? s[g + 1].*at : n;
      std::memmove(p + 3 * (from - 1 - g), p + 3 * from, 3 * (to - from) * sizeof(float));
    }
  };
  close(xyz, *points, &Sparse::at);
  if (safe_xyz) close(safe_xyz, last_safe_[k], &Sparse::safe);                 // (every sparse point is a safe one)
  *points -= gone;
  last_safe_[k] -= gone;
  s.clear();
}

void CloudBuilder::Split(const std::array<float*, 4>& xyz, std::array<size_t, 4>* points, std::vector<float>* stops) const {
  for (int k = 0; k < 4; ++k) {
    std::vector<Sparse>& s = sparse_[k];
    float* p = xyz[k];
    const size_t n = (*points)[k], gone = s.size();
    for (size_t g = 0; g < gone; ++g) {
      const float* q = p + 3 * static_cast<size_t>(s[g].at);
      stops->insert(stops->end(), q, q + 3);
    }
    for (size_t g = 0; g < gone; ++g) {                                        // moves up what lies between two that go (they stand in the order of the pixels)
      const size_t from = static_cast<size_t>(s[g].at) + 1, to = g + 1 < gone ? s[g + 1].at : n;
      std::memmove(p + 3 * (from - 1 - g), p + 3 * from, 3 * (to - from) * sizeof(float));
    }
    (*points)[k] = n - gone;
    s.clear();
  }
}

void CloudBuilder::Thin(const CloudOptions& opt, const std::array<float*, 4>& xyz, const std::array<float*, 4>& safe_xyz, std::array<size_t, 4>* points, std::array<size_t, 4>* safe_points) const {
  EmptyCells();
  for (int k = 0; k < 4; ++k) {
    ThinWindow(k, opt, xyz[k], safe_xyz[k], &(*points)[k]);
    (*safe_points)[k] = last_safe_[k];
  }
}

// ComputeSafe() has decided what every pixel's point is; this writes them down, and which of them are to be thinned (sparse_)
size_t CloudBuilder::RulePoints(int k, const F7Pipeline::Output& out, const CloudOptions& opt, float* xyz, float* safe_xyz) const {
  constexpr int H = f7::kWinH, W = f7::kWinW;
  const int stride = std::max(1, opt.stride);
  const size_t base = static_cast<size_t>(k) * H * W;
  const float K = static_cast<float>(f7::kK), cx = centre_[k][0], cy = centre_[k][1], cz = centre_[k][2];
  const bool cells = opt.sparse_cell > 0.f;
  const float nearest = K / opt.range_min;
  float *p = xyz, *ps = safe_xyz, range[W];
  uint32_t safe = 0;
  sparse_[k].clear();
  for (int r = 0; r < H; r += stride) {
    const size_t row = static_cast<size_t>(r) * W;
    const float *q = out.q + base + row, *tr = out.trust + base + row, *value = safe_[k].data() + row, *ray = rays_[k].data() + 3 * row;
    const uint8_t *st = out.state + base + row, *use = use_[k].data() + row;
    const float* front = opt.sure_rule || (cells && opt.front_stops) ? front_[k].data() + row : nullptr;
    auto add = [&](int c, float m, bool is_safe, bool is_sparse) {
      if (is_sparse) sparse_[k].push_back({static_cast<uint32_t>((p - xyz) / 3), safe});
      p[0] = cx + ray[3 * c] * m;
      p[1] = cy + ray[3 * c + 1] * m;
      p[2] = cz + ray[3 * c + 2] * m;
      p += 3;
      if (!is_safe) return;
      ++safe;
      if (ps) { std::memcpy(ps, p - 3, 3 * sizeof(float)); ps += 3; }
    };
    for (int c = 0; c < W; ++c) range[c] = K / std::max(value[c], 1e-3f);
    for (int c = 0; c < W; c += stride) {
      if (opt.keep_filled && st[c] == 2) {                                     // (test only: a filled value as it is)
        const float m = K / std::max(q[c], 1e-3f);
        if (q[c] > 0.f && m >= opt.range_min && m <= opt.range_max) add(c, m, false, false);
        continue;
      }
      if (opt.sure_rule) {
        if (value[c] > 0.f) add(c, range[c], use[c] != 1, false);
        if (front[c] > 0.f) add(c, K / front[c], true, cells);
        continue;
      }
      if (!(value[c] > 0.f)) continue;
      const uint8_t u = use[c];
      if (u != 4) add(c, range[c], u != 1, cells && u != 1 && (opt.sparse_fill || (u == 7 && opt.sparse_edge) || (u == 3 && opt.sparse_weak)));
      if (front && front[c] > 0.f && range[c] - K / front[c] >= opt.front_gap) add(c, K / front[c], true, true);
      if (u != 4 && u != 5) continue;
      const bool sparse = cells && (!(tr[c] >= opt.sparse_trust) || q[c] > nearest);   // an uncertain own reading, which only has to end the map's rays: thinned it marks no obstacle
      float m = K / std::min(q[c], nearest);                                   // (nearer than the lower range limit: a surface at that limit)
      if (sparse && m < opt.rule.near_range) m = std::max(opt.range_min, opt.stop_factor * m);
      add(c, m, true, sparse);
    }
  }
  last_safe_[k] = safe;
  return static_cast<size_t>(p - xyz) / 3;
}

size_t CloudBuilder::Points(int k, const F7Pipeline::Output& out, const CloudOptions& opt, float* xyz, float* safe_xyz) const {
  if ((opt.own_rule || opt.sure_rule) && opt.safe_fill_radius > 0) return RulePoints(k, out, opt, xyz, safe_xyz);
  sparse_[k].clear();
  constexpr int H = f7::kWinH, W = f7::kWinW;
  const int stride = std::max(1, opt.stride);
  const size_t base = static_cast<size_t>(k) * H * W;
  const float K = static_cast<float>(f7::kK), least = opt.trust_min, near = opt.range_min, far = opt.range_max;
  const float cx = centre_[k][0], cy = centre_[k][1], cz = centre_[k][2];
  const int filled = opt.keep_filled ? 1 : 0;
  static const float kNone[W] = {};
  float range[W];
  int32_t own[W], keep[W];                                                     // the pixel's own value is taken (else the safe one); it gives a point
  float *p = xyz, *ps = safe_xyz;
  size_t safe = 0;
  for (int r = 0; r < H; r += stride) {
    const size_t row = static_cast<size_t>(r) * W;
    const float *q = out.q + base + row, *tr = out.trust + base + row, *sv = opt.safe_fill_radius > 0 ? safe_[k].data() + row : kNone;
    const uint8_t* st = out.state + base + row;
    const float* ray = rays_[k].data() + 3 * row;
#if CV_SIMD128
    const cv::v_float32x4 zero = cv::v_setzero_f32(), v_least = cv::v_setall_f32(least), v_near = cv::v_setall_f32(near), v_far = cv::v_setall_f32(far);
    const cv::v_int32x4 two = cv::v_setall_s32(2), v_filled = cv::v_setall_s32(-filled);
    for (int c = 0; c < W; c += 4) {                                           // the same as in the other branch, four at a time
      const cv::v_int32x4 s = cv::v_reinterpret_as_s32(cv::v_load_expand_q(st + c));
      const cv::v_float32x4 qv = cv::v_load(q + c), av = cv::v_load(sv + c);
      const cv::v_int32x4 o = cv::v_select(s == two, v_filled, cv::v_reinterpret_as_s32(cv::v_load(tr + c) >= v_least));
      const cv::v_float32x4 m = cv::v_setall_f32(K) / cv::v_max(cv::v_select(cv::v_reinterpret_as_f32(o), qv, av), cv::v_setall_f32(1e-3f));
      cv::v_store(own + c, o);
      cv::v_store(keep + c, (s != cv::v_setzero_s32()) & cv::v_reinterpret_as_s32(qv > zero) & (o | cv::v_reinterpret_as_s32(av > zero)) & cv::v_reinterpret_as_s32((m >= v_near) & (m <= v_far)));
      cv::v_store(range + c, m);
    }
#else
    for (int c = 0; c < W; ++c) {
      const int s = st[c], o = s == 2 ? filled : tr[c] >= least;               // (a trust that is not a number counts as no trust)
      const float v = o ? q[c] : sv[c], m = K / std::max(v, 1e-3f);
      own[c] = o;
      keep[c] = (s != 0) & (q[c] > 0.f) & (o | (sv[c] > 0.f)) & (m >= near) & (m <= far);
      range[c] = m;
    }
#endif
    for (int c = 0; c < W; c += stride) {
      if (!keep[c]) continue;
      p[0] = cx + ray[3 * c] * range[c];
      p[1] = cy + ray[3 * c + 1] * range[c];
      p[2] = cz + ray[3 * c + 2] * range[c];
      p += 3;
      if (own[c]) continue;
      ++safe;
      if (ps) { std::memcpy(ps, p - 3, 3 * sizeof(float)); ps += 3; }
    }
  }
  last_safe_[k] = safe;
  return static_cast<size_t>(p - xyz) / 3;
}

}  // namespace depth_estimation
