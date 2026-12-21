#include "hx_pool.h"
#include "depth_estimation_ros2/f7_pipeline.hpp"

#include <thread>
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

#include "depth_estimation_ros2/band_stop.h"
#include "depth_estimation_ros2/fine_refine.h"
#include "depth_estimation_ros2/fisheye_pieces.h"
#include "depth_estimation_ros2/side_choice.h"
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
GridCfg MakeGrid(int scale, double hx = 1.0, int grid_w = 0) {
  GridCfg g{};
  const double pxd = f7::kPxd * scale, rad = 180.0 / f7::kPi;
  g.pxr = pxd * rad;
  g.PH = R8(120 * pxd); g.PW = R8(208 * pxd);
  g.H = g.PH; g.WIN = g.PH;
  g.K = f7::kK * scale;
  g.RW = (grid_w > 0 ? grid_w : f7::kGridW) * scale; g.RH = f7::kGridH * scale;
  g.rpxr = g.pxr * hx;                                   // round 36: the columns may be finer than the rows and the windows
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
  bool hxon = false;             // round 36: the network on finer columns (Options::hx / grid_w)
  GridCfg gx, gfx;               // ... its output grid and its input grid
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

  // ---- engine
  std::ifstream f(opt.engine_path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open the TensorRT engine " + opt.engine_path + " (run python3 scripts/download_models.py, or build it with scripts/build_engine.py)");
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
  const GridCfg& ge = m.hxon ? m.gx : m.g;                          // the engine's grids
  const GridCfg& gef = m.hxon ? m.gfx : m.gf;
  const int gh4 = ge.RH / 4, gw4 = ge.RW / 4;                      // 56 x 72
  const int ih = gef.RH / 4, iw = gef.RW / 4;                      // 112 x 144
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
    if (!opt.refine_model2.empty()) {  // R28 cascade: the second stage (own workspace), run after the first on its output
      std::ifstream rf2(opt.refine_model2, std::ios::binary);
      if (!rf2) throw std::runtime_error("cannot open the second refinement weights " + opt.refine_model2);
      const std::vector<char> rb2((std::istreambuf_iterator<char>(rf2)), std::istreambuf_iterator<char>());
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
      std::ifstream sf(opt.side_model, std::ios::binary);
      if (!sf) throw std::runtime_error("cannot open the side-choice weights " + opt.side_model + " (make them with scripts/export_side.py)");
      const std::vector<char> sb((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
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
      std::ifstream pf(opt.protect_model, std::ios::binary);
      if (!pf) throw std::runtime_error("cannot open the protection detector " + opt.protect_model + " (make it with scripts/export_protect.py)");
      const std::vector<char> pb((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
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
    if (o->refine_model.empty()) o->refine_model = path("f7_refine_r26_fast.frf");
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
  return network + (mode == "refine4" ? "_b224_s2d_t6s.plan" : "_b224_s2d.plan");
}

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
void CloudBuilder::ComputeSafe(int k, const F7Pipeline::Output& out, const CloudOptions& opt) const {
  const int H = f7::kWinH, W = f7::kWinW, R = opt.safe_fill_radius;
  const size_t base = static_cast<size_t>(k) * H * W, n = static_cast<size_t>(H) * W;
  const float* q = out.q + base;
  const uint8_t* st = out.state + base;
  const float* tr = out.trust + base;
  const float K = static_cast<float>(f7::kK);
  std::vector<float>& tq = trusted_[k];   // the trusted values (0 elsewhere)
  std::vector<float>& sv = safe_[k];
  tq.assign(n, 0.f); sv.assign(n, 0.f);
  const float qlo = K / opt.range_max, qhi = K / opt.range_min;
  for (size_t i = 0; i < n; ++i)
    if (st[i] == 1 && tr[i] >= opt.trust_min && q[i] >= qlo && q[i] <= qhi) tq[i] = q[i];
  if (opt.safe_fill_continue) {
    static const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1}, DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    for (int r = 0; r < H; ++r) {
      for (int c = 0; c < W; ++c) {
        const size_t i = static_cast<size_t>(r) * W + c;
        if (st[i] == 0 || tq[i] > 0.f) continue;                 // no value at all, or trusted
        float best = 0.f;
        for (int d = 0; d < 8; ++d) {
          for (int s = 1; s <= R; ++s) {
            const int rr = r + s * DY[d], cc = c + s * DX[d];
            if (rr < 0 || rr >= H || cc < 0 || cc >= W) break;
            const float d1 = tq[static_cast<size_t>(rr) * W + cc];
            if (!(d1 > 0.f)) continue;
            const int r2 = rr + 3 * DY[d], c2 = cc + 3 * DX[d];
            float d2 = d1;
            if (r2 >= 0 && r2 < H && c2 >= 0 && c2 < W && tq[static_cast<size_t>(r2) * W + c2] > 0.f) d2 = tq[static_cast<size_t>(r2) * W + c2];
            best = std::max(best, std::min(std::max(d1 - (d2 - d1) / 3.f * s, 0.85f * d1), 1.15f * d1));
            break;
          }
        }
        sv[i] = best;
      }
    }
  } else {   // a separable sliding maximum
    std::vector<float> tmp(n, 0.f), line(static_cast<size_t>(std::max(H, W)));
    for (int r = 0; r < H; ++r) {
      const float* src = &tq[static_cast<size_t>(r) * W];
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
        line[r] = m;
      }
      for (int r = 0; r < H; ++r) sv[static_cast<size_t>(r) * W + c] = line[r];
    }
  }
}

void CloudBuilder::PrepareSafe(const F7Pipeline::Output& out, const CloudOptions& opt) const {
  if (opt.safe_fill_radius <= 0) return;
  std::thread t1([&] { ComputeSafe(1, out, opt); }), t2([&] { ComputeSafe(2, out, opt); }), t3([&] { ComputeSafe(3, out, opt); });
  ComputeSafe(0, out, opt);
  t1.join(); t2.join(); t3.join();
  for (bool& b : safe_ready_) b = true;
}

size_t CloudBuilder::Append(int k, const F7Pipeline::Output& out, const CloudOptions& opt, std::vector<float>* xyz, std::vector<float>* safe_xyz) const {
  const int H = f7::kWinH, W = f7::kWinW, stride = std::max(1, opt.stride);
  const size_t base = static_cast<size_t>(k) * H * W;
  const float* q = out.q + base;
  const uint8_t* st = out.state + base;
  const float* tr = out.trust + base;
  const float* ray = rays_[k].data();
  const float K = static_cast<float>(f7::kK);
  const float cx = centre_[k][0], cy = centre_[k][1], cz = centre_[k][2];
  const size_t before = xyz->size();
  last_safe_[k] = 0;
  const int R = opt.safe_fill_radius;
  if (R > 0) {
    if (!safe_ready_[k]) ComputeSafe(k, out, opt);   // not prepared for this set: this window alone
    safe_ready_[k] = false;                          // one set, one use
  }
  const float* sv = R > 0 ? safe_[k].data() : nullptr;
  for (int r = 0; r < H; r += stride) {
    for (int c = 0; c < W; c += stride) {
      const size_t i = static_cast<size_t>(r) * W + c;
      if (st[i] == 0 || !(q[i] > 0.f)) continue;
      float qi = q[i];
      bool safe = false;
      if (st[i] == 2) {
        if (!opt.keep_filled) {
          if (sv && sv[i] > 0.f) { qi = sv[i]; safe = true; } else continue;
        }
      } else if (tr[i] < opt.trust_min) {
        if (sv && sv[i] > 0.f) { qi = sv[i]; safe = true; } else continue;
      }
      const float range = K / std::max(qi, 1e-3f);
      if (range < opt.range_min || range > opt.range_max) continue;
      xyz->push_back(cx + ray[3 * i] * range);
      xyz->push_back(cy + ray[3 * i + 1] * range);
      xyz->push_back(cz + ray[3 * i + 2] * range);
      if (safe) {
        ++last_safe_[k];
        if (safe_xyz) safe_xyz->insert(safe_xyz->end(), xyz->end() - 3, xyz->end());
      }
    }
  }
  return (xyz->size() - before) / 3;
}

}  // namespace depth_estimation
