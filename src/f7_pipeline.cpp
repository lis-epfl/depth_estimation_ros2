#include "depth_estimation_ros2/f7_pipeline.hpp"

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

#include "depth_estimation_ros2/fine_refine.h"
#include "depth_estimation_ros2/fisheye_pieces.h"
#include "depth_estimation_ros2/sph_fused.h"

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
GridCfg MakeGrid(int scale) {
  GridCfg g{};
  const double pxd = f7::kPxd * scale, rad = 180.0 / f7::kPi;
  g.pxr = pxd * rad;
  g.PH = R8(120 * pxd); g.PW = R8(208 * pxd);
  g.H = g.PH; g.WIN = g.PH;
  g.K = f7::kK * scale;
  g.RW = f7::kGridW * scale; g.RH = f7::kGridH * scale;
  g.rpxr = g.pxr;
  const double pxd_a = f7::kPxdRows * scale;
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

using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

}  // namespace

struct F7Pipeline::Impl {
  Options opt;
  TrtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  cudaStream_t stream = nullptr;
  GridCfg g, gf;                 // output grid, fine (input) grid
  void* h = nullptr;             // kernel handles
  void* hf = nullptr;
  void* refine = nullptr;        // fine refinement stage (null = off)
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
    if (h) sph_destroy(h);
    if (hf) sph_destroy(hf);
    if (refine) frf_destroy(refine);
    for (auto& kv : dev) cudaFree(kv.second.first);
    for (void* p : pinned) cudaFreeHost(p);
    if (stream) cudaStreamDestroy(stream);
  }
};

F7Pipeline::F7Pipeline(const Options& opt, const RigCalib& rig) : impl_(new Impl) {
  Impl& m = *impl_;
  m.opt = opt;
  m.g = MakeGrid(1);
  m.gf = MakeGrid(2);
  if (m.gf.PH != f7::kPieceH || m.gf.PW != f7::kPieceW || m.g.H != f7::kWinH || m.g.WIN != f7::kWinW)
    throw std::runtime_error("internal: grid constants disagree");

  // ---- engine
  std::ifstream f(opt.engine_path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open the TensorRT engine " + opt.engine_path + " (build it with scripts/build_engine.py)");
  std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  m.runtime.reset(nvinfer1::createInferRuntime(m.logger));
  if (!m.runtime) throw std::runtime_error("TensorRT: createInferRuntime failed");
  m.engine.reset(m.runtime->deserializeCudaEngine(blob.data(), blob.size()));
  if (!m.engine)
    throw std::runtime_error("TensorRT could not load " + opt.engine_path +
                             " (engines are specific to the GPU model and the TensorRT version: rebuild with scripts/build_engine.py)");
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
  const int gh4 = m.g.RH / 4, gw4 = m.g.RW / 4;                    // 56 x 72
  const int ih = m.gf.RH / 4, iw = m.gf.RW / 4;                    // 112 x 144
  expect("input_lr", nvinfer1::DataType::kHALF, {8, 48, ih, iw});
  expect("output_logit", nvinfer1::DataType::kFLOAT, {4, 64, gh4, gw4});
  expect("output_x3", nvinfer1::DataType::kFLOAT, {4, 3, gh4, gw4});
  if (m.engine->getTensorFormat("input_lr") != nvinfer1::TensorFormat::kHWC8)
    throw std::runtime_error("engine input 'input_lr' is not in HWC8 layout: rebuild the engine with scripts/build_engine.py");

  // ---- stream, buffers
  Check(cudaStreamCreateWithFlags(&m.stream, cudaStreamNonBlocking), "cudaStreamCreate");
  const size_t ng = static_cast<size_t>(4) * m.g.RH * m.g.RW, nf = static_cast<size_t>(4) * m.gf.RH * m.gf.RW;
  const size_t nw = static_cast<size_t>(kWinPixels);
  m.Alloc("pieces", 4 * PiecePreprocessor::PieceBytes());
  m.Alloc("rig", 16 * sizeof(float));
  m.Alloc("lr", static_cast<size_t>(8) * ih * iw * 48 * 2);
  m.Alloc("vl_fine", nf); m.Alloc("vr_fine", nf);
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
  SphCheck(sph_set_disp_offset(m.h, opt.disp_offset), "sph_set_disp_offset");

  if (!m.context->setTensorAddress("input_lr", m.D("lr")) || !m.context->setTensorAddress("output_logit", m.D("logit")) ||
      !m.context->setTensorAddress("output_x3", m.D("x3")))
    throw std::runtime_error("TensorRT: setTensorAddress failed");

  // ---- optional fine refinement stage (weights uploaded once here; its two kernels join the captured GPU stages)
  if (!opt.refine_model.empty()) {
    std::ifstream rf(opt.refine_model, std::ios::binary);
    if (!rf) throw std::runtime_error("cannot open the refinement weights " + opt.refine_model + " (make them with scripts/export_refine.py)");
    const std::vector<char> rb((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
    const size_t wsb = frf_workspace_bytes(rb.data(), rb.size(), m.g.RH, m.g.RW, 4);
    if (wsb == 0) throw std::runtime_error("refinement weights " + opt.refine_model + ": " + frf_last_error());
    m.refine = frf_create(rb.data(), rb.size(), m.Alloc("refine_ws", wsb), wsb, m.g.RH, m.g.RW, 4);
    if (!m.refine) throw std::runtime_error("refinement stage: " + std::string(frf_last_error()));
    if (opt.refine_debug) {
      m.Alloc("disp_net", ng * 4);
      m.Alloc("disp_ref", ng * 4);
    }
  }

  std::ostringstream s;
  s << "F7 engine " << opt.engine_path << " (" << blob.size() / (1 << 20) << " MiB), grid " << m.g.RH << "x" << m.g.RW << " (rendered " << m.g.RHF
    << " rows, area mode " << sph_area_mode(m.h) << "), input " << m.gf.RH << "x" << m.gf.RW << " from pieces " << m.gf.PH << "x" << m.gf.PW
    << ", windows " << m.g.H << "x" << m.g.WIN << ", gate " << (opt.gate ? "on" : "off") << ", blend " << (opt.blend ? "on" : "off") << ", fill "
    << opt.fill_radius;
  if (m.refine) s << "; " << frf_describe(m.refine) << " [" << opt.refine_model << "]";
  if (opt.disp_offset != 0.f) s << "; disparity offset " << opt.disp_offset << " px";
  m.description = s.str();
}

F7Pipeline::~F7Pipeline() = default;

uint8_t* F7Pipeline::AllocPieces() { return static_cast<uint8_t*>(impl_->Pinned(4 * PiecePreprocessor::PieceBytes())); }

std::string F7Pipeline::Describe() const { return impl_->description; }

void F7Pipeline::EnableGpuPieces(const RigCalib& rig, const std::array<cv::Mat, 4>& keep) {
  Impl& m = *impl_;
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

int F7Pipeline::image_width() const { return impl_->img_w; }
int F7Pipeline::image_height() const { return impl_->img_h; }

uint8_t* F7Pipeline::AllocImages() {
  if (!impl_->gpu_pieces) throw std::runtime_error("AllocImages: call EnableGpuPieces first");
  Impl& m = *impl_;
  const size_t bytes = static_cast<size_t>(4) * m.img_h * m.img_w * 3;
  if (!m.integrated) return static_cast<uint8_t*>(m.Pinned(bytes));
  void* h = nullptr;
  void* d = nullptr;
  Check(cudaHostAlloc(&h, bytes, cudaHostAllocMapped), "cudaHostAlloc");
  m.pinned.push_back(h);
  Check(cudaHostGetDevicePointer(&d, h, 0), "cudaHostGetDevicePointer");
  m.mapped[h] = d;
  return static_cast<uint8_t*>(h);
}

F7Pipeline::Output F7Pipeline::Run(const uint8_t* pieces, F7Timing* timing) { return RunAny(pieces, false, true, timing); }

void F7Pipeline::SetRig(const float rig[16]) {
  Impl& m = *impl_;
  if (!m.h_rig) m.h_rig = static_cast<float*>(m.Pinned(16 * sizeof(float)));
  Check(cudaStreamSynchronize(m.stream), "SetRig sync");  // the staging buffer may still feed the previous copy
  std::memcpy(m.h_rig, rig, 16 * sizeof(float));
  // same device buffer as the constructor's upload: sph_geometry (in the captured graph too) reads it at every Run
  Check(cudaMemcpyAsync(m.D("rig"), m.h_rig, 16 * sizeof(float), cudaMemcpyHostToDevice, m.stream), "rig upload");
}

F7Pipeline::Output F7Pipeline::RunImages(const uint8_t* images, bool bgr, F7Timing* timing) {
  if (!impl_->gpu_pieces) throw std::runtime_error("RunImages: call EnableGpuPieces first");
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
    SphCheck(sph_rectify_tex_s2d(m.hf, m.D("rig"), m.D("pieces"), m.D("lr"), m.D("vl_fine"), m.D("vr_fine"), st), "sph_rectify_tex_s2d");
    SphCheck(sph_geometry(m.h, m.D("rig"), st), "sph_geometry");
    SphCheck(sph_minpool2(m.D("vl_fine"), m.D("vl"), 4, m.g.RH, m.g.RW, st), "sph_minpool2");
    SphCheck(sph_minpool2(m.D("vr_fine"), m.D("vr"), 4, m.g.RH, m.g.RW, st), "sph_minpool2");
    if (marks) mark(&T.rectify_ms);
    if (!m.context->enqueueV3(st)) throw std::runtime_error("TensorRT: enqueueV3 failed");
    if (marks) mark(&T.engine_ms);
    SphCheck(sph_d2s(m.h, m.D("logit"), m.D("x3"), m.opt.gate_ratio, m.opt.gate_diff, m.opt.gate_live, m.opt.gate ? 1 : 0, m.D("disp"), m.D("occ"),
                     m.D("conf"), st), "sph_d2s");
    if (marks) mark(&T.head_ms);
    if (m.refine) {  // fine refinement of disp in place (between the head and the warp's row snap)
      const size_t db = static_cast<size_t>(4) * m.g.RH * m.g.RW * 4;
      if (m.opt.refine_debug) Check(cudaMemcpyAsync(m.D("disp_net"), m.D("disp"), db, cudaMemcpyDeviceToDevice, st), "debug copy");
      if (frf_run(m.refine, m.D("lr"), m.D("vl"), m.D("vr"), m.D("disp"), m.D("occ"), m.D("conf"), st) != 0)
        throw std::runtime_error(std::string("frf_run: ") + frf_last_error());
      if (m.opt.refine_debug) Check(cudaMemcpyAsync(m.D("disp_ref"), m.D("disp"), db, cudaMemcpyDeviceToDevice, st), "debug copy");
      if (marks) mark(&T.refine_ms);
    }
    SphCheck(sph_warp(m.h, m.D("disp"), m.D("vl"), m.D("dr"), m.D("wr"), st), "sph_warp");
    if (marks) mark(&T.warp_ms);
    SphCheck(sph_fuse2(m.h, m.D("disp"), m.D("dr"), m.D("vl"), m.D("vr"), m.D("wr"), m.D("occ"), m.D("conf"), m.D("q"), m.D("ok"), m.D("tr"),
                       m.opt.blend ? 1 : 0, m.opt.fill_radius, st), "sph_fuse2");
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

size_t CloudBuilder::Append(int k, const F7Pipeline::Output& out, const CloudOptions& opt, std::vector<float>* xyz) const {
  const int H = f7::kWinH, W = f7::kWinW, stride = std::max(1, opt.stride);
  const size_t base = static_cast<size_t>(k) * H * W;
  const float* q = out.q + base;
  const uint8_t* st = out.state + base;
  const float* tr = out.trust + base;
  const float* ray = rays_[k].data();
  const float K = static_cast<float>(f7::kK);
  const float cx = centre_[k][0], cy = centre_[k][1], cz = centre_[k][2];
  const size_t before = xyz->size();
  for (int r = 0; r < H; r += stride) {
    for (int c = 0; c < W; c += stride) {
      const size_t i = static_cast<size_t>(r) * W + c;
      if (st[i] == 0 || !(q[i] > 0.f)) continue;
      if (st[i] == 2) {
        if (!opt.keep_filled) continue;
      } else if (tr[i] < opt.trust_min) {
        continue;
      }
      const float range = K / std::max(q[i], 1e-3f);
      if (range < opt.range_min || range > opt.range_max) continue;
      xyz->push_back(cx + ray[3 * i] * range);
      xyz->push_back(cy + ray[3 * i + 1] * range);
      xyz->push_back(cz + ray[3 * i + 2] * range);
    }
  }
  return (xyz->size() - before) / 3;
}

}  // namespace depth_estimation
