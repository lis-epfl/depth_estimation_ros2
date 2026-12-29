// depth_offline: the node's pipeline on image files, without ROS. For checks, benchmarks and debugging.
//
//   depth_offline (--engine FILE.plan | --models DIR) --calib kalibr_imucam_chain.yaml [--lens-terms lens_terms.env] [--theta-max a,b,c,d]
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
// --cloud node: the cloud exactly as the node publishes it with config/depth_omninxt_params.yaml: trust 0.7, safe cloud (radius 8), and with network f9 (or its
//   engine) own reading or safe value, stop points (docs/how_it_works.md), a covered camera (--covered-voxel 0.2). Without it: the trusted pixels only, at
//   --trust-min 0.9. Either way every part can be set by itself: --trust-min T, --safe-fill PIXELS, --own-rule 0|1, --safe-near M, --safe-near-trust T, --safe-near-trust-filled T,
//   --safe-sparse CELL_M, --safe-sparse-trust T, --safe-stop-factor F, --safe-front-stops true|false, --safe-front-gap M, --safe-guard-gap M,
//   --safe-sparse-edge|weak|fill true|false.
// --tables PREFIX writes the piece tables PREFIX_cam<k>_{mapx,mapy}.bin (float32 [528,920]) and _ok.bin (uint8) and exits.
// --view 8|4: prints what the body masks hide of the view and what ~/get_camera_info reports with camera_info_vfov_deg 0 and that many
// camera_info_cones (needs --calib, reads --mask-dir, no engine) and exits.
// --covered-voxel V: the node's covered_camera_voxel (default 0 = off): a camera whose picture shows nothing (its contrast is printed) and a pair that measures
//   next to nothing (the trusted share of every pair is printed), with the node's
//   default view of 110 x 100 deg, or with --covered-cones 8|4 the view worked out from the calibration (camera_info_vfov_deg 0).
// --iters N repeats the last set N times, prints timing statistics and in how many repetitions the output differed from the first run in
// any byte (0 is right). --cpu-pieces: make the pieces on the CPU (OpenCV) instead of the
// GPU; --no-graph: launch the GPU stages one by one; --stage-timing: time every GPU stage (synchronises after each).
// --protect-model FILE [--protect-thr T]: round 30's learned protection mask of the stage's rule (scripts/export_protect.py; T <= 0 or
//   absent: the file's threshold); needs --refine-model.
// Without --engine: the node's own choice of the engine in DIR for --network f10|f9|f8|f7 (default f10, as the node), --mode (default refine) and --columns
//   (default 0 = the node's rule). --fast auto|true|false = the node's parameter fast_engine (round 37, docs/engines.md): the engine
//   with the network's own kernels and the direct stages around it. auto (default): for the networks f9 and f10, or for an engine file *_ops.plan;
//   true: for any engine given with --engine; false: never (with network f9: the engine of f8 in its place). --engine-ops FILE: another kernel library.
//   There is no fall-back here: what cannot run is an error. --self-test: the node's start-up check of the fast engine first.
// --calibration-watch FILE: the node's calibration alarm (docs/calibration_and_masks.md) over the sets of the list, which are taken to be one second apart: one line per set
//   in FILE, the verdict on the ten sets that end with it. --row-map FILE: with this row map. --write-row-map FILE: makes the row map of the list's sets (some minutes of a
//   flight right after the calibration, one set per second).
// --second-look (with --models): the fast engine for five pairs per run (docs/how_it_works.md). Its place comes from the set before in
//   the list: a set that stands alone has to be given twice.
// --fast-decode (with the fast engine): the images through the package's own JPEG decoder, as with the node's parameter fast_decode; the outputs are the same.
// --map-poses FILE (with --cloud node): the cloud for a map of voxels, as the node makes it when it knows its pose (map_cloud.hpp, docs/map_builder.md). One line per set of the list:
//   "x y z qx qy qz qw" = the cloud's frame in the map's frame at the set's stamp, then "x y z" for every other drone whose place is known (map frame); "-" = no pose (the cloud as without).
//   --map-voxel 0.1 --map-min-points 2 --map-half-xy 5.3 --map-half-z 2.3 --zone-side 0.35 --zone-along 0.35 --zone-d2 0.05: the node's parameters of these names.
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

#include <time.h>

#include <algorithm>
#include <atomic>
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

#include "depth_estimation_ros2/view_cones.hpp"
#include "depth_estimation_ros2/calibration_watch.hpp"
#include "depth_estimation_ros2/covered_camera.hpp"
#include "depth_estimation_ros2/f7_pipeline.hpp"
#include "depth_estimation_ros2/map_cloud.hpp"
#include "depth_estimation_ros2/workers.hpp"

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

double ThreadCpuMs() {
  timespec t;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return 1e3 * t.tv_sec + 1e-6 * t.tv_nsec;
}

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
      } else if (k == "--band-stop" || k == "--refine4-debug" || k == "--side-features" || k == "--self-test" || k == "--fast-decode" || k == "--second-look") {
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
    if (!a.count("lens-terms") && !LensTermsBeside(a["calib"]).empty())
      std::fprintf(stderr, "note: %s belongs to this calibration and is NOT used here (the node uses it): --lens-terms\n", LensTermsBeside(a["calib"]).c_str());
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
        if (keep[k].cols != rig.cam[k].width || keep[k].rows != rig.cam[k].height) throw std::runtime_error("the mask of cam" + std::to_string(k) + " has another size than the camera");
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

    if (a.count("view")) {
      std::array<const uint8_t*, 4> mask;
      for (int k = 0; k < 4; ++k) mask[k] = keep[k].empty() ? nullptr : keep[k].data;
      const HiddenView hidden = HiddenByMasks(rig, mask);
      std::printf("the body masks hide %.2f %% of the view, %.2f %% of what lies 12 to 42 deg below the horizon\n", 100 * hidden.all, 100 * hidden.floor);
      for (const ViewCone& c : MeasuredView(rig, mask, std::stoi(a["view"])))
        std::printf("view_%d: from (%.4f, %.4f, %.4f) m, azimuth %.2f deg, tilt %.2f deg, hfov %.2f deg, vfov %.2f deg (%.1f .. %.1f deg above the horizontal)\n", c.index, c.centre[0], c.centre[1], c.centre[2], std::remainder(c.azimuth, 2 * f7::kPi) * 180 / f7::kPi, c.tilt_deg, c.hfov_deg, c.vfov_deg, c.tilt_deg - c.vfov_deg / 2, c.tilt_deg + c.vfov_deg / 2);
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
    // the engine: the file given, or what the node would load from --models
    const std::string fast = get("fast", "auto");
    if (fast != "auto" && fast != "true" && fast != "false") throw std::runtime_error("--fast must be auto, true or false");
    bool use_fast = false, f9 = false, f10 = false;   // f9: with --cloud node, the cloud rule that belongs to f9 (and f10: what differs with it)
    if (!a.count("engine")) {
      if (!a.count("models")) throw std::runtime_error("--engine FILE or --models DIR is required");
      if (!a.count("mode")) a["mode"] = "refine";
      const std::string net = get("network", "f10"), mode = a["mode"];
      if (!F7Pipeline::KnownNetwork(net)) throw std::runtime_error("--network must be f10, f9, f8 or f7");
      f9 = F7Pipeline::IsFastNetwork(net); f10 = net == "f10";
      double col = std::stod(get("columns", "0"));
      if (col == 0) col = net != "f7" && mode != "refine4" ? 2 : 1;
      if (!a.count("hx")) a["columns"] = std::to_string(col);
      const std::string ff = fast == "false" ? "" : F7Pipeline::FastEngineFile(mode, net, col, flags.count("second-look") > 0);
      if (f9 && fast != "false" && ff.empty())
        throw std::runtime_error("network " + net + " exists for columns 2 and the modes f7 and refine only (--fast false: the engine of f8 in its place)");
      if (fast == "true" && ff.empty()) throw std::runtime_error("--fast true: only the networks f9 and f10 have a fast engine");
      if (flags.count("second-look") && ff.empty()) throw std::runtime_error("--second-look needs network f9 on the fast engine");
      std::string f = F7Pipeline::EngineFileForMode(mode, net);
      if (col != 1) f.insert(f.size() - 5, col == 1.5 ? "_c15" : "_c20");
      use_fast = !ff.empty();
      a["engine"] = a["models"] + "/" + (use_fast ? ff : f);
    } else {
      if (flags.count("second-look")) throw std::runtime_error("--second-look goes with --models; a file given as --engine says itself how many pairs it takes");
      f9 = use_fast = fast == "true" || (fast == "auto" && F7Pipeline::IsFastEngineFile(a["engine"]));
      f10 = f9 && F7Pipeline::FastNetworkOf(a["engine"]) == "f10";
    }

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
    po.safe_share = std::stof(get("safe-share", get("cloud", "trusted") == "node" ? std::to_string(kSafeShare) : "0"));   // networks with two values per cell: the trust of an uncertain pixel says where its ray may end
    po.fair_trust = std::stof(get("fair-trust", std::to_string(kFairTrust)));      // an uncertain pixel of at least this trust may mark an obstacle together with its neighbours
    if (use_fast) {
      F7Pipeline::SetFast(&po, a["engine"]);
      po.engine_ops_file = get("engine-ops", "");
      if (cpu_pieces) throw std::runtime_error("the fast engine reads the camera images on the GPU: not with --cpu-pieces");
    }
    F7Pipeline pipe(po, rig);
    if (!cpu_pieces) pipe.EnableGpuPieces(rig, keep);
    std::printf("%s\n", pipe.Describe().c_str());
    if (flags.count("self-test")) {
      std::string report;
      const double ta = Now();
      const std::string wrong = pipe.SelfTest(&report);
      if (!wrong.empty()) throw std::runtime_error(wrong);
      std::printf("self-test passed (%s), %.0f ms\n", report.c_str(), Now() - ta);
    }
    CloudBuilder cloud(rig);
    CloudOptions cl;
    const std::string form = get("cloud", "trusted");
    if (form != "node" && form != "trusted") throw std::runtime_error("--cloud must be node or trusted, not " + form);
    auto part = [&](const char* name, const char* trusted, const char* node) { return get(name, form == "node" ? node : trusted); };
    cl.trust_min = std::stof(part("trust-min", "0.9", "0.7"));
    cl.stride = std::stoi(get("stride", "1"));
    cl.range_max = std::stof(get("range-max", "40"));
    cl.safe_fill_continue = get("safe-rule", "continue") != "max";   // continue (default) | max
    cl.safe_fill_radius = std::stoi(part("safe-fill", "0", "8"));   // round 36: untrusted pixels -> points at the nearest trusted range within this many window pixels
    const std::string own_rule = part("own-rule", "0", f9 ? "1" : "0");
    if (own_rule != "0" && own_rule != "1" && own_rule != "true" && own_rule != "false") throw std::runtime_error("--own-rule must be 0 or 1");
    cl.own_rule = own_rule == "1" || own_rule == "true";       // own reading or safe value by what lies around the pixel (own_or_fill.hpp)
    cl.rule.near_range = std::stof(get("safe-near", "4"));    // 0: an uncertain near reading gives no point
    cl.sure_rule = pipe.Probabilities() && po.safe_share > 0.f && cl.safe_fill_radius > 0;   // the network says itself where an uncertain ray may end (sure_or_safe.hpp)
    cl.sure.near_range = cl.rule.near_range;
    cl.sure.support = std::stoi(get("safe-support", std::to_string(SureRule().support)));   // as the node: so many of its 24 neighbours must confirm an uncertain near reading (was left at 6 until 2026-12-25)
    cl.sure.around = std::stoi(get("safe-around", "8"));       // 0: the network's safe value alone ends the ray
    cl.sure.company = std::stoi(get("safe-company", std::to_string(SureRule().company)));   // so many of its 24 neighbours must end as near as a stop; 0: every stop stays
    cl.rule.near_trust = std::stof(get("safe-near-trust", "0.10"));
    cl.rule.near_trust_filled = std::stof(get("safe-near-trust-filled", "0.10"));
    cl.sparse_cell = std::stof(part("safe-sparse", "0", f10 ? "0.14" : "0.1"));
    if (cl.sparse_cell > 0.f) cl.sparse_cell = std::max(0.05f, cl.sparse_cell);      // at most one of the uncertain points per cell of this size [m] (0 = all; the node's default: 0.1, with f10 0.14)
    cl.sparse_trust = std::stof(part("safe-sparse-trust", "1", "0.4"));
    cl.stop_factor = std::stof(part("safe-stop-factor", "1", "0.8"));  // thinned uncertain readings stand at this share of the distance read (the node's default: 0.8)
    cl.front_stops = part("safe-front-stops", "false", "true") == "true";   // a thinned point where the nearest continuation lies in front of the pixel's point (the node's default: true)
    cl.front_gap = std::stof(get("safe-front-gap", "0.1"));   // [m] where it lies at least this much nearer
    cl.rule.guard_gap = std::stof(get("safe-guard-gap", "0.1"));   // [m] the same in front of an own reading below trust_min
    cl.sparse_edge = get("safe-sparse-edge", "true") == "true";
    cl.sparse_weak = get("safe-sparse-weak", "false") == "true";
    cl.sparse_fill = get("safe-sparse-fill", "false") == "true";
    CoveredCamera cover, cover_map;   // cover_map: the keep points for the cloud of the map's voxels, at the pitch of those voxels as in the node
    const double covered_voxel = std::stod(part("covered-voxel", "0", f9 ? "0.2" : "0"));
    std::array<const uint8_t*, 4> mask{};
    std::vector<ViewCone> views;
    if (covered_voxel > 0) {
      for (int k = 0; k < 4; ++k) {
        mask[k] = keep[k].empty() ? nullptr : keep[k].data;
        ViewCone c;
        c.index = k; c.azimuth = rig.cam[k].azimuth; c.tilt_deg = 8; c.hfov_deg = 110; c.vfov_deg = 100;
        std::copy(std::begin(rig.cam[k].C), std::end(rig.cam[k].C), c.centre);
        views.push_back(c);
      }
      if (a.count("covered-cones")) views = MeasuredView(rig, mask, std::stoi(a["covered-cones"]));
      cover.Init(rig, views, mask, covered_voxel);
    }
    // The cloud for a map of voxels: the poses of the sets
    struct MapSet {
      bool known = false;
      MapPose pose;
      std::vector<std::array<double, 3>> zones;
    };
    std::vector<MapSet> map_sets;
    MapCloudOptions map_opt;
    MapCloud map_cloud;
    if (a.count("map-poses")) {
      if (form != "node") throw std::runtime_error("--map-poses needs --cloud node");
      if (!(cl.sparse_cell > 0.f)) throw std::runtime_error("--map-poses needs sparse points (--safe-sparse above 0)");
      map_opt.voxel = std::stod(get("map-voxel", "0.1"));
      map_opt.min_points = std::stoi(get("map-min-points", "2"));
      map_opt.half_xy = std::stod(get("map-half-xy", "5.3"));
      map_opt.half_z = std::stod(get("map-half-z", "2.3"));
      map_opt.zone_side = std::stod(get("zone-side", "0.35"));
      map_opt.zone_along = std::stod(get("zone-along", "0.35"));
      map_opt.zone_d2 = std::stod(get("zone-d2", "0.05"));
      if (!(map_opt.voxel >= 0.02 && map_opt.voxel <= 1) || map_opt.min_points < 1 || map_opt.min_points > 255) throw std::runtime_error("--map-voxel must be 0.02 to 1 m, --map-min-points 1 to 255");
      if (!(map_opt.half_xy >= 1 && map_opt.half_xy <= 12 && map_opt.half_z >= 0.5 && map_opt.half_z <= 6)) throw std::runtime_error("--map-half-xy must be 1 to 12 m, --map-half-z 0.5 to 6 m");
      if (!(map_opt.zone_side >= 0 && map_opt.zone_side <= 2 && map_opt.zone_along >= 0 && map_opt.zone_along <= 2 && map_opt.zone_d2 >= 0 && map_opt.zone_d2 <= 0.5))
        throw std::runtime_error("--zone-side and --zone-along must be 0 to 2 m, --zone-d2 0 to 0.5 per m");
      if (MapCloud::Fit(&map_opt)) std::printf("map cloud: so many voxels cannot be sorted: only %.1f m to the sides and %.1f m up and down are\n", map_opt.half_xy, map_opt.half_z);
      if (covered_voxel > 0) cover_map.Init(rig, views, mask, std::min(covered_voxel, map_opt.voxel));
      std::ifstream f(a["map-poses"]);
      std::string line;
      while (std::getline(f, line)) {
        MapSet m;
        std::istringstream in(line);
        std::vector<double> v;
        for (double x; in >> x;) v.push_back(x);
        if (v.size() >= 7 && (v.size() - 7) % 3 == 0) {
          const double n = std::sqrt(v[3] * v[3] + v[4] * v[4] + v[5] * v[5] + v[6] * v[6]), x = v[3] / n, y = v[4] / n, z = v[5] / n, w = v[6] / n;
          if (!(n > 1e-9) || !std::isfinite(n) || !std::isfinite(v[0] + v[1] + v[2]))
            throw std::runtime_error("--map-poses: line " + std::to_string(map_sets.size() + 1) + " holds a quaternion of length zero or a number that is none");
          const double R[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)};
          std::copy(R, R + 9, m.pose.R);
          std::copy(v.begin(), v.begin() + 3, m.pose.t);
          for (size_t k = 7; k < v.size(); k += 3) m.zones.push_back({v[k], v[k + 1], v[k + 2]});
          m.known = true;
        } else if (line.find('-') == std::string::npos || !v.empty()) {
          throw std::runtime_error("--map-poses: line " + std::to_string(map_sets.size() + 1) + " is neither a pose (7 numbers and 3 per other drone) nor \"-\"");
        }
        map_sets.push_back(m);
      }
      if (map_sets.size() != sets.size()) throw std::runtime_error("--map-poses has " + std::to_string(map_sets.size()) + " lines, the list has " + std::to_string(sets.size()) + " sets");
    }
    std::array<std::vector<float>, 4> win_xyz;
    std::vector<float> stops_xyz;
    const auto dumps = Split(get("dump", ""), ',');
    uint8_t* pieces = cpu_pieces ? pipe.AllocPieces() : nullptr;
    uint8_t* imgbuf = cpu_pieces ? nullptr : pipe.AllocImages();
    const size_t ib = cpu_pieces ? 0 : static_cast<size_t>(pipe.image_height()) * pipe.image_width() * pipe.image_channels();
    const size_t pb = PiecePreprocessor::PieceBytes();
    const int iters = std::stoi(get("iters", "0"));
    Stats s_dec, s_pre, s_gpu, s_cloud, s_up, s_pcs, s_rect, s_eng, s_head, s_side, s_refine, s_warp, s_merge, s_down;

    std::array<cv::Mat, 4> img;
    std::array<std::vector<uint8_t>, 4> jpeg;
    std::array<FastJpeg, 4> decoder;
    std::atomic<int> own{0}, opencv{0};             // images decoded by the one and the other
    const bool fast_decode = flags.count("fast-decode") > 0;
    if (fast_decode) {
      if (cpu_pieces || pipe.image_channels() != 4) throw std::runtime_error("--fast-decode needs the fast engine");
      std::vector<std::vector<uint8_t>> parts;
      for (int k = 0; k < 4; ++k) {
        parts.push_back(pipe.ReadBlocks(k));
        decoder[k].Only(pipe.image_width(), pipe.image_height(), parts[k]);
      }
      std::string why = pipe.CheckReadBlocks(imgbuf);
      if (why.empty()) why = CheckFastJpeg(pipe.image_width(), pipe.image_height(), parts);
      if (!why.empty()) throw std::runtime_error("--fast-decode: " + why);
      cover.Only(pipe.image_width(), parts);
    }
    std::unique_ptr<CalibrationWatch> watch;
    std::ofstream watch_out;
    std::vector<CalibrationWatch::Match> watch_all;
    int watch_judged = 0, watch_alarms = 0, watch_first[3] = {-1, -1, -1};     // (first set from which on the file counts as fitting / not fitting)
    double watch_ms = 0;
    if (a.count("calibration-watch") || a.count("write-row-map")) {
      if (cpu_pieces) throw std::runtime_error("the calibration alarm reads the camera images of the GPU preprocessing: not with --cpu-pieces");
      watch = std::make_unique<CalibrationWatch>(rig, keep, CalibrationWatch::Options());
      if (a.count("row-map")) {
        RowMap m;
        std::string wrong = m.Load(a["row-map"]);
        if (wrong.empty()) wrong = watch->UseMap(m);
        if (!wrong.empty()) throw std::runtime_error("--row-map: " + wrong);
      }
      if (a.count("calibration-watch")) {
        watch_out.open(a["calibration-watch"]);
        if (!watch_out) throw std::runtime_error("cannot write " + a["calibration-watch"]);
        watch_out << "# set matches picture_sets judged alarm row_shift_deg row_shift_against_map_deg median_row_difference_deg places_seen_by_three_cameras distance_shift_deg "
                     "camera turn_deg share next_share counts(0 nothing yet, 1 fits, 2 does not fit) "
                     "matches_that_agree_cam01 cam12 cam23 cam30(0: this pair could not be compared, so 1 is no good sign)\n";
      }
    }
    Workers workers(fast_decode ? 4 : 0);
    std::vector<float> xyz, xyz0;
    std::vector<uint8_t> out0;                      // the first run of the repeated set: q, trust, state
    size_t not_repeated = 0;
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
              if (img[k].empty()) throw std::runtime_error("cannot decode " + S.img[k]);
            } else if (fast_decode && decoder[k].Decode(jpeg[k].data(), jpeg[k].size(), pipe.image_width(), pipe.image_height(), imgbuf + k * ib, static_cast<size_t>(4) * pipe.image_width(),
                                                         [&](std::function<void()> f) { workers.Run(std::move(f)); })) {
              ++own;
            } else {  // decode into the page-locked image buffer
              ++opencv;
              const std::string wrong = DecodeImage(jpeg[k].data(), jpeg[k].size(), pipe.image_width(), pipe.image_height(), pipe.image_channels(), &img[k], imgbuf + k * ib);
              if (!wrong.empty()) throw std::runtime_error(S.img[k] + ": " + wrong);
            }
            const double tb = Now();
            if (cpu_pieces) pre.Run(k, img[k], PiecePreprocessor::Encoding::kBgr, pieces + k * pb);
            return tb - ta;
          });
        }
        double dec = 0;
        for (auto& f : fut) dec = std::max(dec, f.get());
        const double t1 = Now();
        F7Timing tm;
        const F7Pipeline::Output all = cpu_pieces ? pipe.Run(pieces, &tm) : pipe.RunImages(imgbuf, true, &tm);
        const double tk = Now();
        const unsigned black = covered_voxel > 0 && !cpu_pieces ? cover.Black(imgbuf, pipe.image_width(), pipe.image_height(), pipe.image_channels()) : 0;
        const double look_ms = Now() - tk;
        std::array<float, 4> share{};
        const double tw = Now();
        const unsigned weak = covered_voxel > 0 ? cover.Weak(all.state, all.trust, black, &share) : 0;
        const double weak_ms = Now() - tw;
        const F7Pipeline::Output o{all.q, cover.State(all.q, all.state, all.trust, black, weak, cl.sure_rule), all.trust};
        const double t2 = Now();
        xyz.clear();
        size_t n = 0;
        const size_t set_index = si;
        if (!map_sets.empty() && map_sets[set_index].known) {   // the cloud for a map of voxels, as the node makes it with a pose (map_cloud.hpp)
          const MapSet& ms = map_sets[set_index];
          std::array<float*, 4> at{};
          std::array<size_t, 4> points{};
          for (int k = 0; k < 4; ++k) {
            win_xyz[k].resize(3 * CloudBuilder::kMost);
            at[k] = win_xyz[k].data();
            points[k] = cloud.Window(k, o, cl, at[k]);
          }
          stops_xyz.clear();
          cloud.Split(at, &points, &stops_xyz);
          if (black || weak) {                                   // the keep points of a covered side end rays as well, and must not mark
            const size_t before = stops_xyz.size();
            stops_xyz.resize(before + 3 * cover_map.most());
            stops_xyz.resize(before + 3 * cover_map.Points(black, weak, stops_xyz.data() + before, cover_map.most()));
          }
          MapCloud::Span span[4];
          size_t readings = 0;
          for (int k = 0; k < 4; ++k) { span[k] = {at[k], points[k]}; readings += points[k]; }
          xyz.resize(3 * (readings + stops_xyz.size() / 3));
          std::vector<double> zones;
          for (const auto& z : ms.zones) zones.insert(zones.end(), z.begin(), z.end());
          MapCloud::Stats mst;
          n = map_cloud.Run(span, 4, stops_xyz.data(), stops_xyz.size() / 3, ms.pose, reinterpret_cast<const double(*)[3]>(zones.data()), static_cast<int>(ms.zones.size()), map_opt, xyz.data(), &mst);
          xyz.resize(3 * n);
          if (it == 0) std::printf("%s: map cloud: %zu readings (%zu in the zones of %zu other drones), %zu stops -> %zu readings that may mark + %zu single points\n", S.out.c_str(), mst.readings, mst.in_zone,
                                   ms.zones.size(), mst.stops_in, mst.marking, n - mst.marking);
        } else {
          cloud.PrepareSafe(o, cl);   // safe cloud: the four windows in four threads (no-op when it is off)
          for (int k = 0; k < 4; ++k) n += cloud.Append(k, o, cl, &xyz);
          if (black || weak) {
            xyz.resize(3 * (n + cover.most()));
            n += cover.Points(black, weak, xyz.data() + 3 * n, cover.most());
            xyz.resize(3 * n);
          }
        }
        const double t3 = Now();
        if (it > 0) {
          s_dec.Add(dec); s_pre.Add(t1 - t0); s_gpu.Add(t2 - t1); s_cloud.Add(t3 - t2);
          s_up.Add(tm.upload_ms); s_pcs.Add(tm.pieces_ms); s_rect.Add(tm.rectify_ms); s_eng.Add(tm.engine_ms); s_head.Add(tm.head_ms); s_side.Add(tm.side_ms); s_refine.Add(tm.refine_ms); s_warp.Add(tm.warp_ms);
          s_merge.Add(tm.merge_ms); s_down.Add(tm.download_ms);
          const size_t nb = F7Pipeline::kWinPixels;
          if (std::memcmp(out0.data(), o.q, nb * 4) != 0 || std::memcmp(out0.data() + nb * 4, o.trust, nb * 4) != 0 || std::memcmp(out0.data() + nb * 8, o.state, nb) != 0 || xyz != xyz0)
            ++not_repeated;
          continue;
        }
        if (covered_voxel > 0 && !cpu_pieces) {
          std::printf("%s: contrast", S.out.c_str());
          for (int k = 0; k < 4; ++k) std::printf(" %d", cover.Contrast(imgbuf + k * ib, k, pipe.image_width(), pipe.image_channels()));
          std::printf(" of 255, pictures that show nothing: %s (%.3f ms)\n", black ? std::to_string(black).c_str() : "none", look_ms);
        }
        if (covered_voxel > 0) {
          std::printf("%s: trusted share of the pairs", S.out.c_str());
          for (int p = 0; p < 4; ++p) std::printf(" cam%d+%d %.2f %%", p, cover.second(p), 100.0 * share[p]);
          std::printf(", weak pairs: %u (bits; %.3f ms)\n", weak, weak_ms);
        }
        const size_t nw = F7Pipeline::kWinPixels;
        size_t covered = 0, filled = 0, trusted = 0;
        for (size_t i = 0; i < nw; ++i) {
          covered += o.state[i] == 1;
          filled += o.state[i] == 2;
          trusted += o.state[i] == 1 && o.trust[i] >= cl.trust_min;
        }
        if (const double bad = F7Pipeline::BrokenShare(all, tm)) std::printf("WARNING: %s: the network's numbers are not finite at %.2f %% of the picture\n", S.out.c_str(), 100 * bad);
        if (reps > 1) {
          out0.resize(nw * 9);
          std::memcpy(out0.data(), o.q, nw * 4);
          std::memcpy(out0.data() + nw * 4, o.trust, nw * 4);
          std::memcpy(out0.data() + nw * 8, o.state, nw);
          xyz0 = xyz;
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
        if (watch) {
          const double t = ThreadCpuMs();
          const int found = watch->Look(imgbuf, pipe.image_channels(), o.q, o.state, o.trust, static_cast<double>(si));
          const CalibrationWatch::Verdict v = watch->Judge();
          const int counts = static_cast<int>(watch->Settle(v, static_cast<double>(si)));
          if (watch_first[counts] < 0) watch_first[counts] = static_cast<int>(si);
          watch_ms += ThreadCpuMs() - t;
          if (a.count("write-row-map")) watch_all.insert(watch_all.end(), watch->matches().end() - found, watch->matches().end());
          watch_judged += v.judged;
          watch_alarms += v.alarm;
          char s[260];
          std::snprintf(s, sizeof s, "%zu %d %d %d %d %.5f %.5f %.5f %d %.5f %d %.4f %.3f %.3f %d %d %d %d %d\n", si, v.matches, v.sets, v.judged, v.alarm, v.plain.shift_deg, v.with_map ? v.map.shift_deg : -1.0,
                        v.plain.rows_deg, v.shared, v.with_shared ? v.both.shift_deg : -1.0, v.fit().camera, v.fit().turn_deg, v.fit().share, v.fit().next, counts, v.plain.agree[0],
                        v.plain.agree[1], v.plain.agree[2], v.plain.agree[3]);
          if (watch_out.is_open()) watch_out << s;
        }
        std::printf("%s: measured %.1f %%, filled %.1f %%, trust >= %.2f on %.1f %% of the window pixels; %zu points; prep %.1f ms, gpu %.1f ms\n",
                    S.out.c_str(), 100.0 * covered / nw, 100.0 * filled / nw, cl.trust_min, 100.0 * trusted / nw, n, t1 - t0, t2 - t1);
        if (tm.look_pair >= 0) std::printf("  second look: pair %d, rows %d - %d\n", tm.look_pair, tm.look_row, tm.look_row + 223);
      }
    }
    if (watch) {
      auto from = [](int set) { return set < 0 ? std::string("never") : "from set " + std::to_string(set) + " on"; };
      std::printf("calibration alarm: on in %d of %d verdicts (%zu sets); warning (several seconds of verdicts agree): %s, 'fits': %s; %.2f ms of one core per set\n", watch_alarms, watch_judged, sets.size(),
                  from(watch_first[2]).c_str(), from(watch_first[1]).c_str(), watch_ms / sets.size());
    }
    if (a.count("write-row-map")) {
      if (watch_alarms > 0) throw std::runtime_error("no row map is written: the calibration does not fit these images");
      const std::string wrong = watch->MakeMap(watch_all).Save(a["write-row-map"], a["calib"]);
      if (!wrong.empty()) throw std::runtime_error(wrong);
      std::printf("row map of %zu matches written to %s\n", watch_all.size(), a["write-row-map"].c_str());
    }
    if (fast_decode) std::printf("images decoded by the package's own decoder: %d, by OpenCV: %d\n", own.load(), opencv.load());
    if (iters > 0) {
      std::printf("timing over %d repetitions of the last set:\n", iters);
      std::printf("  %s: %s   [JPEG decode alone, slowest camera: %s]\n", cpu_pieces ? "decode + pieces (4 threads)" : "decode (4 threads)        ",
                  s_pre.Str().c_str(), s_dec.Str().c_str());
      std::printf("  GPU (upload .. download):    %s\n", s_gpu.Str().c_str());
      std::printf("  point cloud (CPU):           %s\n", s_cloud.Str().c_str());
      std::printf("  output different from the first run in %zu of %d repetitions\n", not_repeated, iters);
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
