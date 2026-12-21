// depth_offline: the node's pipeline on image files, without ROS. For checks, benchmarks and debugging.
//
//   depth_offline --engine f7.plan --calib kalibr_imucam_chain.yaml [--lens-terms lens_terms.env] [--theta-max a,b,c,d]
//                 [--fov-limit-deg 103] [--mask-dir DIR] [--trust-min 0.9] [--stride 1] [--iters N] [--stage-timing]
//                 [--dump name,name,...] [--tables PREFIX] [--refine-model f7_refine.frf [--refine-debug]] [--disp-offset px]
//                 (--images cam0 cam1 cam2 cam3 --out PREFIX | --list FILE)
//
// --list FILE: one set per line: "cam0 cam1 cam2 cam3 out_prefix". Per set it writes raw little-endian arrays:
//   PREFIX_q.bin      float32 [4,264,264]   18 / range in metres (0 = no value)
//   PREFIX_state.bin  uint8   [4,264,264]   0 no value, 1 measured, 2 filled
//   PREFIX_trust.bin  float32 [4,264,264]
//   PREFIX_cloud.bin  float32 [n,3]         points in the body frame (trust / range / stride options applied)
//   PREFIX_<name>.bin for every --dump name (see F7Pipeline::Debug; "pieces" = the RGBA pieces [4,528,920,4])
// --tables PREFIX writes the piece tables PREFIX_cam<k>_{mapx,mapy}.bin (float32 [528,920]) and _ok.bin (uint8) and exits.
// --iters N repeats the last set N times and prints timing statistics. --cpu-pieces: make the pieces on the CPU (OpenCV) instead of the
// GPU; --no-graph: launch the GPU stages one by one; --stage-timing: time every GPU stage (synchronises after each).
// --protect-model FILE [--protect-thr T]: round 30's learned protection mask of the stage's rule (scripts/export_protect.py; T <= 0 or
//   absent: the file's threshold); needs --refine-model.
// --mode f7|refine|refine4 --models DIR (round 34): the node's depth modes (F7Pipeline::ApplyMode; model files in DIR; the engine is still
//   --engine: the t6s engine for refine4). Refinement 4's parts one by one: --side-model FILE (scripts/export_side.py; needs --refine-model
//   and --protect-model), --pass2-tau T, --band-stop, --seg-ratio R; --refine4-debug keeps copies after its steps (--dump r4_c5,r4_mask,
//   r4_side,r4_code,r4_stage,r4_pass2; --side-features: + r4_feat).
// --refine-model FILE: the optional fine refinement stage (scripts/export_refine.py); --refine-debug also keeps the disparity before /
// after it (--dump disp_net,disp_ref).
//
// Evaluation input (instead of fisheye images; e.g. rendered DEV frames whose pieces exist already):
//   depth_offline --engine f7.plan --pieces-list FILE [--iters N] [--stage-timing] [--no-graph] [--dump ...] [--refine-model F ...]
// FILE: one set per line "pieces_file rig_file out_prefix". pieces_file = the four RGBA pieces, uint8 [4,528,920,4] (R, G, B, alpha 255
// where the lens sees the pixel, all four bytes 0 elsewhere: what the GPU / CPU preprocessing makes from fisheye images); rig_file =
// float32 [16] little-endian (per camera: centre x, y, z [m] and window azimuth [rad]: RigArray's layout). The pieces go through the
// --cpu-pieces upload path; the set's rig is copied into the pipeline's device rig buffer before the set runs (F7Pipeline::SetRig; the
// geometry kernels read that buffer at every run, inside the CUDA graph too, so pair frames, rectification and merge follow each set's
// rig). No calibration is read (--calib, --mask-dir, --lens-terms are ignored: the lens tables only make pieces from fisheye images)
// and no point cloud is written (its rays would need the set's rig); q / state / trust / dumps as above. --iters repeats the last set.
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "depth_estimation_ros2/f7_pipeline.hpp"

using namespace depth_estimation;

namespace {

void WriteBin(const std::string& path, const void* data, size_t bytes) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

std::vector<std::string> Split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, sep))
    if (!item.empty()) out.push_back(item);
  return out;
}

double Now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Stats {
  std::vector<double> v;
  void Add(double x) { v.push_back(x); }
  std::string Str() {
    if (v.empty()) return "-";
    std::sort(v.begin(), v.end());
    const double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    char buf[160];
    std::snprintf(buf, sizeof buf, "mean %.3f, median %.3f, 95 %% %.3f, max %.3f ms", mean, v[v.size() / 2], v[std::min(v.size() - 1, v.size() * 95 / 100)],
                  v.back());
    return buf;
  }
};

std::vector<char> ReadFile(const std::string& path, size_t expect) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot read " + path);
  const auto size = static_cast<size_t>(f.tellg());
  if (size != expect) throw std::runtime_error(path + ": " + std::to_string(size) + " bytes, expected " + std::to_string(expect));
  std::vector<char> b(size);
  f.seekg(0);
  f.read(b.data(), static_cast<std::streamsize>(size));
  if (!f) throw std::runtime_error("cannot read " + path);
  return b;
}

// --pieces-list: pre-made RGBA pieces and a rig per set (see the header)
// round 34: refinement 4's options and the depth modes (shared by both inputs)
void Refine4Options(std::map<std::string, std::string>& a, const std::map<std::string, bool>& fl, F7Pipeline::Options* po) {
  auto get = [&](const std::string& k, const std::string& d) { return a.count(k) ? a[k] : d; };
  po->side_model = get("side-model", "");
  po->pass2_tau = std::stof(get("pass2-tau", "0"));
  po->seg_ratio = std::stof(get("seg-ratio", "0"));
  po->band_stop = fl.count("band-stop") && fl.at("band-stop");
  po->refine4_debug = fl.count("refine4-debug") && fl.at("refine4-debug");
  po->side_features = fl.count("side-features") && fl.at("side-features");
  if (a.count("mode")) {
    std::string err;
    if (!F7Pipeline::ApplyMode(po, a["mode"], get("models", ""), &err)) throw std::runtime_error(err);
  }
}

int RunPiecesList(std::map<std::string, std::string>& a, const std::map<std::string, bool>& flags, bool stage, bool no_graph,
                  bool refine_debug) {
  auto get = [&](const std::string& k, const std::string& d) { return a.count(k) ? a[k] : d; };
  struct PSet {
    std::string pieces, rig, out;
  };
  std::vector<PSet> sets;
  {
    std::ifstream f(a["pieces-list"]);
    if (!f) throw std::runtime_error("cannot read " + a["pieces-list"]);
    std::string line;
    while (std::getline(f, line)) {
      const auto t = Split(line, ' ');
      if (t.size() == 3) sets.push_back({t[0], t[1], t[2]});
      else if (!t.empty()) throw std::runtime_error(a["pieces-list"] + ": expected \"pieces_file rig_file out_prefix\", got: " + line);
    }
  }
  if (sets.empty()) throw std::runtime_error(a["pieces-list"] + ": no set");
  if (!a.count("engine")) throw std::runtime_error("--engine is required");
  auto read_rig = [](const std::string& path, float r[16]) {
    const std::vector<char> b = ReadFile(path, 16 * sizeof(float));
    std::memcpy(r, b.data(), b.size());
    for (int i = 0; i < 16; ++i)
      if (!std::isfinite(r[i])) throw std::runtime_error(path + ": non-finite rig value");
  };
  float r0[16];
  read_rig(sets[0].rig, r0);
  RigCalib rig;  // only the centres and azimuths matter to the pipeline's constructor (its initial rig upload); every set sets its own
  rig.source = sets[0].rig;
  for (int k = 0; k < 4; ++k) {
    for (int i = 0; i < 3; ++i) rig.cam[k].C[i] = r0[4 * k + i];
    rig.cam[k].azimuth = r0[4 * k + 3];
  }
  F7Pipeline::Options po;
  po.engine_path = a["engine"];
  po.stage_timing = stage;
  po.cuda_graph = !no_graph;
  po.refine_model = get("refine-model", "");
  po.refine_model2 = get("refine-model2", "");   // R28 cascade
  po.protect_model = get("protect-model", "");   // R30 protection mask
  po.protect_thr = std::stof(get("protect-thr", "0"));
  po.refine_debug = refine_debug;
  po.disp_offset = std::stof(get("disp-offset", "0"));
po.hx = std::stod(get("hx", "1")); po.grid_w = std::stoi(get("grid-w", "0"));   // finer columns: the column rate and the pair windows in grid columns
  if (a.count("columns")) {   // --columns 1 | 1.5 | 2: the node's setting (pair windows of 384 / 512 grid columns)
    po.hx = std::stod(a["columns"]);
    po.grid_w = po.hx == 1.5 ? 384 : po.hx == 2.0 ? 512 : 0;
  }
  Refine4Options(a, flags, &po);
  F7Pipeline pipe(po, rig);
  std::printf("%s; input: pre-made pieces + per-set rig (--pieces-list %s, %zu sets)\n", pipe.Describe().c_str(), a["pieces-list"].c_str(),
              sets.size());
  const auto dumps = Split(get("dump", ""), ',');
  const size_t pb = 4 * PiecePreprocessor::PieceBytes();
  uint8_t* pieces = pipe.AllocPieces();
  const int iters = std::stoi(get("iters", "0"));
  const float trust_min = std::stof(get("trust-min", "0.9"));
  Stats s_read, s_gpu, s_up, s_rect, s_eng, s_head, s_side, s_refine, s_warp, s_merge, s_down;
  for (size_t si = 0; si < sets.size(); ++si) {
    const PSet& S = sets[si];
    const double t0 = Now();
    {
      std::ifstream f(S.pieces, std::ios::binary | std::ios::ate);
      if (!f) throw std::runtime_error("cannot read " + S.pieces);
      if (static_cast<size_t>(f.tellg()) != pb)
        throw std::runtime_error(S.pieces + ": " + std::to_string(static_cast<size_t>(f.tellg())) + " bytes, expected " + std::to_string(pb) +
                                 " (RGBA pieces [4,528,920,4] uint8)");
      f.seekg(0);
      f.read(reinterpret_cast<char*>(pieces), static_cast<std::streamsize>(pb));  // straight into the page-locked upload buffer
      if (!f) throw std::runtime_error("cannot read " + S.pieces);
    }
    float r[16];
    read_rig(S.rig, r);
    const double t1 = Now();
    const int reps = (si + 1 == sets.size()) ? 1 + iters : 1;
    for (int it = 0; it < reps; ++it) {
      const double ta = Now();
      pipe.SetRig(r);
      F7Timing tm;
      const F7Pipeline::Output o = pipe.Run(pieces, &tm);
      const double tb = Now();
      if (it > 0) {
        s_read.Add(t1 - t0); s_gpu.Add(tb - ta);
        s_up.Add(tm.upload_ms); s_rect.Add(tm.rectify_ms); s_eng.Add(tm.engine_ms); s_head.Add(tm.head_ms); s_side.Add(tm.side_ms); s_refine.Add(tm.refine_ms);
        s_warp.Add(tm.warp_ms); s_merge.Add(tm.merge_ms); s_down.Add(tm.download_ms);
        continue;
      }
      const size_t nw = F7Pipeline::kWinPixels;
      size_t covered = 0, filled = 0, trusted = 0;
      for (size_t i = 0; i < nw; ++i) {
        covered += o.state[i] == 1;
        filled += o.state[i] == 2;
        trusted += o.state[i] == 1 && o.trust[i] >= trust_min;
      }
      WriteBin(S.out + "_q.bin", o.q, nw * 4);
      WriteBin(S.out + "_state.bin", o.state, nw);
      WriteBin(S.out + "_trust.bin", o.trust, nw * 4);
      for (const auto& d : dumps) {
        std::vector<uint8_t> b;
        if (!pipe.Debug(d, &b)) throw std::runtime_error("unknown --dump name " + d);
        WriteBin(S.out + "_" + d + ".bin", b.data(), b.size());
      }
      std::printf("%s: measured %.1f %%, filled %.1f %%, trust >= %.2f on %.1f %% of the window pixels; read %.1f ms, gpu %.1f ms\n", S.out.c_str(),
                  100.0 * covered / nw, 100.0 * filled / nw, trust_min, 100.0 * trusted / nw, t1 - t0, tb - ta);
    }
  }
  if (iters > 0) {
    std::printf("timing over %d repetitions of the last set:\n", iters);
    std::printf("  read pieces + rig (once):    %s\n", s_read.Str().c_str());
    std::printf("  GPU (rig + upload .. download): %s\n", s_gpu.Str().c_str());
    if (stage) {
      std::printf("  stages: upload %s\n          rectify %s\n          engine %s\n          head %s\n          side %s\n          refine %s\n"
                  "          warp %s\n          merge %s\n          download %s\n",
                  s_up.Str().c_str(), s_rect.Str().c_str(), s_eng.Str().c_str(), s_head.Str().c_str(), s_side.Str().c_str(), s_refine.Str().c_str(),
                  s_warp.Str().c_str(), s_merge.Str().c_str(), s_down.Str().c_str());
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::map<std::string, std::string> a;
    std::vector<std::string> images;
    bool stage = false, no_graph = false, cpu_pieces = false, refine_debug = false;
    std::map<std::string, bool> flags;
    for (int i = 1; i < argc; ++i) {
      const std::string k = argv[i];
      if (k == "--stage-timing") {
        stage = true;
      } else if (k == "--no-graph") {
        no_graph = true;
      } else if (k == "--cpu-pieces") {
        cpu_pieces = true;
      } else if (k == "--refine-debug") {
        refine_debug = true;
      } else if (k == "--band-stop" || k == "--refine4-debug" || k == "--side-features") {
        flags[k.substr(2)] = true;
      } else if (k == "--images") {
        for (int j = 0; j < 4 && i + 1 < argc; ++j) images.push_back(argv[++i]);
      } else if (k.rfind("--", 0) == 0 && i + 1 < argc) {
        a[k.substr(2)] = argv[++i];
      } else {
        throw std::runtime_error("unknown argument " + k);
      }
    }
    auto get = [&](const std::string& k, const std::string& d) { return a.count(k) ? a[k] : d; };
    if (a.count("pieces-list")) return RunPiecesList(a, flags, stage, no_graph, refine_debug);
    if (!a.count("calib")) throw std::runtime_error("--calib is required (see the header of depth_offline.cpp)");

    CalibOptions co;
    co.fov_limit_deg = std::stod(get("fov-limit-deg", "103"));
    co.lens_terms_file = get("lens-terms", "");
    if (a.count("theta-max")) {
      const auto t = Split(a["theta-max"], ',');
      if (t.size() != 4) throw std::runtime_error("--theta-max needs 4 values");
      for (int k = 0; k < 4; ++k) co.theta_max[k] = std::stod(t[k]);
    }
    const RigCalib rig = LoadRigCalibration(a["calib"], co);
    for (int k = 0; k < 4; ++k)
      std::printf("cam%d: azimuth %.2f deg, centre (%.4f, %.4f, %.4f) m, lens limit %.2f deg, terms (%.2e, %.2e, %.2e)\n", k,
                  rig.cam[k].azimuth * 180 / f7::kPi, rig.cam[k].C[0], rig.cam[k].C[1], rig.cam[k].C[2], rig.cam[k].theta_limit * 180 / f7::kPi,
                  rig.cam[k].p1, rig.cam[k].p2, rig.cam[k].s);

    std::array<cv::Mat, 4> keep;
    if (a.count("mask-dir")) {
      for (int k = 0; k < 4; ++k) {
        keep[k] = cv::imread(a["mask-dir"] + "/cam" + std::to_string(k) + ".png", cv::IMREAD_GRAYSCALE);
        if (keep[k].empty()) throw std::runtime_error("cannot read " + a["mask-dir"] + "/cam" + std::to_string(k) + ".png");
        cv::threshold(keep[k], keep[k], 127, 255, cv::THRESH_BINARY);
      }
    }
    if (a.count("tables")) {
      for (int k = 0; k < 4; ++k) {
        const PieceTable t = BuildPieceTable(rig.cam[k], keep[k].empty() ? nullptr : keep[k].data);
        const std::string p = a["tables"] + "_cam" + std::to_string(k);
        WriteBin(p + "_mapx.bin", t.map_x.data(), t.map_x.size() * 4);
        WriteBin(p + "_mapy.bin", t.map_y.data(), t.map_y.size() * 4);
        WriteBin(p + "_ok.bin", t.ok.data(), t.ok.size());
      }
      std::printf("tables written to %s_cam*\n", a["tables"].c_str());
      return 0;
    }

    struct Set {
      std::vector<std::string> img;
      std::string out;
    };
    std::vector<Set> sets;
    if (a.count("list")) {
      std::ifstream f(a["list"]);
      std::string line;
      while (std::getline(f, line)) {
        const auto t = Split(line, ' ');
        if (t.size() == 5) sets.push_back({{t[0], t[1], t[2], t[3]}, t[4]});
      }
    } else if (images.size() == 4 && a.count("out")) {
      sets.push_back({images, a["out"]});
    }
    if (sets.empty()) throw std::runtime_error("give --images c0 c1 c2 c3 --out PREFIX, or --list FILE");
    if (!a.count("engine")) throw std::runtime_error("--engine is required");

    PiecePreprocessor pre(rig, keep);
    if (a.count("prep-profile")) {
      // --prep-profile N: the piece preprocessing of the first set, N times per configuration
      const int n = std::stoi(a["prep-profile"]);
      std::array<cv::Mat, 4> im;
      for (int k = 0; k < 4; ++k) im[k] = cv::imread(sets[0].img[k], cv::IMREAD_COLOR);
      std::vector<uint8_t> buf(4 * PiecePreprocessor::PieceBytes());
      const int nthreads_default = cv::getNumThreads();
      for (int threads : {nthreads_default, 1}) {
        cv::setNumThreads(threads);
        double st[4] = {0, 0, 0, 0}, s4[4];
        for (int i = 0; i < n; ++i) {
          pre.Run(0, im[0], PiecePreprocessor::Encoding::kBgr, buf.data(), s4);
          for (int j = 0; j < 4; ++j) st[j] += s4[j] / n;
        }
        double wall = 0;
        for (int i = 0; i < n; ++i) {
          const double t0 = Now();
          std::array<std::future<void>, 4> f;
          for (int k = 0; k < 4; ++k)
            f[k] = std::async(std::launch::async, [&, k]() { pre.Run(k, im[k], PiecePreprocessor::Encoding::kBgr, buf.data() + k * PiecePreprocessor::PieceBytes()); });
          for (auto& x : f) x.get();
          wall += (Now() - t0) / n;
        }
        std::printf("cv threads %d: one camera alone: blur %.2f, remap %.2f, colour %.2f, mask %.2f ms; four cameras on four threads: %.2f ms\n", threads, st[0],
                    st[1], st[2], st[3], wall);
      }
      return 0;
    }
    F7Pipeline::Options po;
    po.engine_path = a["engine"];
    po.stage_timing = stage;
    po.cuda_graph = !no_graph;
    po.refine_model = get("refine-model", "");
    po.refine_model2 = get("refine-model2", "");   // R28 cascade
    po.protect_model = get("protect-model", "");   // R30 protection mask
    po.protect_thr = std::stof(get("protect-thr", "0"));
    po.refine_debug = refine_debug;
    po.disp_offset = std::stof(get("disp-offset", "0"));
    po.hx = std::stod(get("hx", "1")); po.grid_w = std::stoi(get("grid-w", "0"));   // finer columns: the column rate and the pair windows in grid columns
    if (a.count("columns")) {   // --columns 1 | 1.5 | 2: the node's setting (pair windows of 384 / 512 grid columns)
      po.hx = std::stod(a["columns"]);
      po.grid_w = po.hx == 1.5 ? 384 : po.hx == 2.0 ? 512 : 0;
    }
    Refine4Options(a, flags, &po);
    F7Pipeline pipe(po, rig);
    if (!cpu_pieces) pipe.EnableGpuPieces(rig, keep);
    std::printf("%s\n", pipe.Describe().c_str());
    CloudBuilder cloud(rig);
    CloudOptions cl;
    cl.trust_min = std::stof(get("trust-min", "0.9"));
    cl.stride = std::stoi(get("stride", "1"));
    cl.range_max = std::stof(get("range-max", "40"));
    cl.safe_fill_continue = get("safe-rule", "continue") != "max";   // continue (default) | max
    cl.safe_fill_radius = std::stoi(get("safe-fill", "0"));   // round 36: untrusted pixels -> points at the nearest trusted range within this many window pixels
    const auto dumps = Split(get("dump", ""), ',');
    uint8_t* pieces = cpu_pieces ? pipe.AllocPieces() : nullptr;
    uint8_t* imgbuf = cpu_pieces ? nullptr : pipe.AllocImages();
    const size_t ib = cpu_pieces ? 0 : static_cast<size_t>(pipe.image_height()) * pipe.image_width() * 3;
    const size_t pb = PiecePreprocessor::PieceBytes();
    const int iters = std::stoi(get("iters", "0"));
    Stats s_dec, s_pre, s_gpu, s_cloud, s_up, s_pcs, s_rect, s_eng, s_head, s_side, s_refine, s_warp, s_merge, s_down;

    std::array<cv::Mat, 4> img;
    std::array<std::vector<uint8_t>, 4> jpeg;
    std::vector<float> xyz;
    for (size_t si = 0; si < sets.size(); ++si) {
      const Set& S = sets[si];
      for (int k = 0; k < 4; ++k) {
        std::ifstream f(S.img[k], std::ios::binary);
        if (!f) throw std::runtime_error("cannot read " + S.img[k]);
        jpeg[k].assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      }
      const int reps = (si + 1 == sets.size()) ? 1 + iters : 1;
      for (int it = 0; it < reps; ++it) {
        const double t0 = Now();
        std::array<std::future<double>, 4> fut;
        for (int k = 0; k < 4; ++k) {
          fut[k] = std::async(std::launch::async, [&, k]() {
            const double ta = Now();
            if (cpu_pieces) {
              img[k] = cv::imdecode(jpeg[k], cv::IMREAD_COLOR);
            } else {  // decode straight into the page-locked upload buffer
              img[k] = cv::Mat(pipe.image_height(), pipe.image_width(), CV_8UC3, imgbuf + k * ib);
              cv::Mat dst = img[k];
              cv::imdecode(jpeg[k], cv::IMREAD_COLOR, &dst);
              if (dst.data != img[k].data) throw std::runtime_error(S.img[k] + ": image size differs from the calibration");
            }
            if (img[k].empty()) throw std::runtime_error("cannot decode " + S.img[k]);
            const double tb = Now();
            if (cpu_pieces) pre.Run(k, img[k], PiecePreprocessor::Encoding::kBgr, pieces + k * pb);
            return tb - ta;
          });
        }
        double dec = 0;
        for (auto& f : fut) dec = std::max(dec, f.get());
        const double t1 = Now();
        F7Timing tm;
        const F7Pipeline::Output o = cpu_pieces ? pipe.Run(pieces, &tm) : pipe.RunImages(imgbuf, true, &tm);
        const double t2 = Now();
        xyz.clear();
        size_t n = 0;
        cloud.PrepareSafe(o, cl);   // safe cloud: the four windows in four threads (no-op when it is off)
        for (int k = 0; k < 4; ++k) n += cloud.Append(k, o, cl, &xyz);
        const double t3 = Now();
        if (it > 0) {
          s_dec.Add(dec); s_pre.Add(t1 - t0); s_gpu.Add(t2 - t1); s_cloud.Add(t3 - t2);
          s_up.Add(tm.upload_ms); s_pcs.Add(tm.pieces_ms); s_rect.Add(tm.rectify_ms); s_eng.Add(tm.engine_ms); s_head.Add(tm.head_ms); s_side.Add(tm.side_ms); s_refine.Add(tm.refine_ms); s_warp.Add(tm.warp_ms);
          s_merge.Add(tm.merge_ms); s_down.Add(tm.download_ms);
          continue;
        }
        const size_t nw = F7Pipeline::kWinPixels;
        size_t covered = 0, filled = 0, trusted = 0;
        for (size_t i = 0; i < nw; ++i) {
          covered += o.state[i] == 1;
          filled += o.state[i] == 2;
          trusted += o.state[i] == 1 && o.trust[i] >= cl.trust_min;
        }
        WriteBin(S.out + "_q.bin", o.q, nw * 4);
        WriteBin(S.out + "_state.bin", o.state, nw);
        WriteBin(S.out + "_trust.bin", o.trust, nw * 4);
        WriteBin(S.out + "_cloud.bin", xyz.data(), xyz.size() * 4);
        for (const auto& d : dumps) {
          std::vector<uint8_t> b;
          if (!pipe.Debug(d, &b)) throw std::runtime_error("unknown --dump name " + d);
          WriteBin(S.out + "_" + d + ".bin", b.data(), b.size());
        }
        std::printf("%s: measured %.1f %%, filled %.1f %%, trust >= %.2f on %.1f %% of the window pixels; %zu points; prep %.1f ms, gpu %.1f ms\n",
                    S.out.c_str(), 100.0 * covered / nw, 100.0 * filled / nw, cl.trust_min, 100.0 * trusted / nw, n, t1 - t0, t2 - t1);
      }
    }
    if (iters > 0) {
      std::printf("timing over %d repetitions of the last set:\n", iters);
      std::printf("  %s: %s   [JPEG decode alone, slowest camera: %s]\n", cpu_pieces ? "decode + pieces (4 threads)" : "decode (4 threads)        ",
                  s_pre.Str().c_str(), s_dec.Str().c_str());
      std::printf("  GPU (upload .. download):    %s\n", s_gpu.Str().c_str());
      std::printf("  point cloud (CPU):           %s\n", s_cloud.Str().c_str());
      if (stage) {
        std::printf("  stages: upload %s\n          pieces %s\n          rectify %s\n          engine %s\n          head %s\n          side %s\n"
                    "          refine %s\n          warp %s\n          merge %s\n          download %s\n",
                    s_up.Str().c_str(), s_pcs.Str().c_str(), s_rect.Str().c_str(), s_eng.Str().c_str(), s_head.Str().c_str(), s_side.Str().c_str(),
                    s_refine.Str().c_str(), s_warp.Str().c_str(), s_merge.Str().c_str(), s_down.Str().c_str());
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "depth_offline: %s\n", e.what());
    return 1;
  }
}
