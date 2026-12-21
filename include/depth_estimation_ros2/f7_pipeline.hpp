// The F7 omnidirectional depth pipeline without ROS: fisheye images -> sphere pieces (CPU) -> rectification, TensorRT engine,
// head, warp and merge (GPU) -> inverse range, state and trust on four 120 x 120 deg windows -> points in the body frame.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "depth_estimation_ros2/rig_calibration.hpp"

namespace depth_estimation {

// ---------------------------------------------------------------------------------------------------------- CPU: pieces --
// One fisheye image -> one RGBA piece [kPieceH, kPieceW, 4] (alpha = 255 where the lens sees the pixel and the body mask keeps
// it, else the whole pixel is 0). Run() may be called for different cameras from different threads at the same time.
class PiecePreprocessor {
 public:
  enum class Encoding { kBgr, kRgb, kMono };
  // keep[k]: optional body mask of camera k in fisheye pixels (CV_8UC1, 0 = masked out), or empty.
  PiecePreprocessor(const RigCalib& rig, const std::array<cv::Mat, 4>& keep);
  // step_ms (optional, 4 values): blur, remap, colour conversion, mask, in milliseconds.
  void Run(int cam, const cv::Mat& image, Encoding enc, uint8_t* dst_rgba, double* step_ms = nullptr);
  static size_t PieceBytes() { return static_cast<size_t>(f7::kPieceH) * f7::kPieceW * 4; }
  int width(int cam) const { return cams_[cam].width; }
  int height(int cam) const { return cams_[cam].height; }
  double valid_fraction(int cam) const { return cams_[cam].valid_fraction; }

 private:
  struct Cam {
    int width = 0, height = 0;
    cv::Rect roi;            // part of the fisheye image the piece reads (blurred per frame)
    cv::Mat map1, map2;      // fixed-point remap tables relative to roi
    cv::Mat mask;            // CV_8UC4: 0xFFFFFFFF where valid
    cv::Mat blurred, piece;  // scratch
    double valid_fraction = 0;
  };
  std::array<Cam, 4> cams_;
};

// ---------------------------------------------------------------------------------------------------------- GPU pipeline --
struct F7Timing {
  double upload_ms = 0, pieces_ms = 0, rectify_ms = 0, engine_ms = 0, head_ms = 0, warp_ms = 0, merge_ms = 0, download_ms = 0, total_ms = 0;
  double refine_ms = 0;        // fine refinement stage (0 when it is off; refinement 4: with its second pass and band-stop)
  double side_ms = 0;          // refinement 4: protection detector + side choice after the head (0 when off)
};

class F7Pipeline {
 public:
  struct Options {
    std::string engine_path;
    // Round 36: the network sees the pairs `hx` times finer ALONG THE BASELINE (1 = 2.2 px/deg on its output grid,
    // matching cells of 1.82 deg; 2 = cells of 0.91 deg) on `grid_w` output columns (0 = 288; a multiple of 32, at most 512): a
    // window of grid_w / (2.2 hx) deg per pair. The engine must match: input_lr [8,48,112,grid_w/2]. The head's result is pooled
    // back to the pipeline's own 288-column grid (the nearest trusted of the fine columns in a pixel), so the fine refinement, the
    // warp and the merge into the camera windows run as they always did. Not with refinement 4.
    double hx = 1.0;
    int grid_w = 0;
    bool gate = true;          // gated hard selection in the head
    float gate_ratio = 1.5f, gate_diff = 1.0f, gate_live = 1e-3f;
    bool blend = true;         // weighted merge of the two runs of a camera
    int fill_radius = 3;       // coverage fill radius in window pixels (0 = off)
    bool stage_timing = false; // synchronise after every stage to time it (slower; diagnostics only)
    bool cuda_graph = true;    // replay the GPU stages as one CUDA graph (less launch overhead; off: launch them one by one)
    // Optional learned fine refinement stage (src/fine_refine.cu): weights file made by scripts/export_refine.py. It refines the
    // disparity of the 4 runs on the native 4.4 px/deg image pair after the head, before the warp. Empty = off (the pipeline is then
    // exactly the one without the stage).
    std::string refine_model;
    // R28 cascade: an optional SECOND stage file applied after the first one, on its output ("" = off; needs refine_model)
    std::string refine_model2;
    // Round 30: optional LEARNED PROTECTION MASK of the stage's no-decrease rule (a .fpd file from scripts/export_protect.py; "" = off,
    // needs refine_model): thin structures stay protected, other edge pixels may move. The mask is computed once per set from the F7
    // disparity; with a cascade it applies to the FIRST stage only (the second keeps the full rule). protect_thr: threshold of the detector's probability (<= 0: the file's default).
    std::string protect_model;
    float protect_thr = 0.f;
    bool refine_debug = false; // with the stage: keep copies of the disparity before / after it (Debug names "disp_net", "disp_ref")
    // Constant added to the head's disparity (grid px) where it is > 0, before the refinement stage and the warp: corrects the TensorRT
    // engine's systematic offset against the network it was built from (shipped Orin engine: +0.0165, measured on the development sets;
    // round 23). 0 = off (output exactly as without it).
    float disp_offset = 0.f;
    // Round 34, REFINEMENT 4 (README "Modes"; round 33's C7): the learned side choice at the head, a .fsc file from scripts/export_side.py
    // ("" = off). Needs refine_model = the stage file it was trained with (its encoder is the side choice's image encoder: checked) and
    // protect_model = the protection detector. With it the head step uses the side-mass rule at gated pixels, the detector runs densely on
    // that head output (its first mask -> the stage's rule at the .fsc's threshold, its second mask -> the side choice's veto), the side
    // choice changes the head output at wide-gated pixels, then the stage runs.
    std::string side_model;
    float pass2_tau = 0.f;       // refinement 4: second, network-free smoothing pass after the stage (tau; 0 = off; refinement 4: 0.15)
    float pass2_sigma = 1.5f;
    bool band_stop = false;      // refinement 4: band-stop of the stage's correction (te 0.04, ws 0.10, supports 28 / 14 / 10 px, binomial 3)
    float seg_ratio = 0.f;       // refinement 4: same-surface bilinear window lookup in the merge (ratio; 0 = the deployed nearest lookup)
    bool refine4_debug = false;  // keep copies after the refinement-4 steps (Debug names r4_c5 [disp, occ, conf], r4_mask, r4_side
                                 // [disp, occ, conf], r4_code, r4_stage, r4_pass2, r4_bs, r4_feat (with side_features))
    bool side_features = false;  // refinement 4 debug: keep the side choice's 55 inputs of every wide-gated pixel (r4_feat)
  };
  F7Pipeline(const Options& opt, const RigCalib& rig);
  ~F7Pipeline();

  // Round 34: the three depth MODES (README "Modes"; ROS parameter / launch argument depth_mode):
  //   "f7"      the network alone (no refinement stage)
  //   "refine"  + the refinement stage refine_model (default models/f7_refine_r26_fast.frf; refine_model / refine_model2 /
  //             protect_model as given)
  //   "refine4" refinement 4: the t6s engine (EngineFileForMode), the stage models/f7_refine_r28_xsm65_p1.frf with the protection
  //             detector models/f7_protect_r30.fpd and the side choice models/f7_side_r33.fsc, the second smoothing pass (tau 0.15),
  //             the band-stop and the same-surface window lookup (ratio 1.1); its files and settings are fixed (overridden here).
  // ApplyMode sets the options of the mode (model files in models_dir); false + *err for an unknown mode.
  static bool ApplyMode(Options* o, const std::string& mode, const std::string& models_dir, std::string* err);
  // The engine file of a mode in models/: "<network>_b224_s2d.plan" (f7, refine), "<network>_b224_s2d_t6s.plan" (refine4).
  // Round 35: `network` = which weights of the same architecture: "f7" (round 19, synthetic training only) or "f8" (trained with real
  // images); ROS parameter / launch argument network. The refinement stages are used with either.
  static std::string EngineFileForMode(const std::string& mode, const std::string& network = "f7");
  static bool KnownNetwork(const std::string& network) { return network == "f7" || network == "f8"; }
  F7Pipeline(const F7Pipeline&) = delete;
  F7Pipeline& operator=(const F7Pipeline&) = delete;

  static constexpr int kWinPixels = 4 * f7::kWinH * f7::kWinW;

  // Page-locked host buffers for the four RGBA pieces [4, kPieceH, kPieceW, 4]. The caller fills one and passes it to Run().
  uint8_t* AllocPieces();

  // Runs one four-camera set. The returned pointers stay valid until the next Run(): q = 18 / range [m] (0 where no value),
  // state (0 no value, 1 measured, 2 filled from a neighbour), trust in [0, 1]; each [4, kWinH, kWinW].
  struct Output {
    const float* q;
    const uint8_t* state;
    const float* trust;
  };
  Output Run(const uint8_t* pieces, F7Timing* timing = nullptr);

  // Evaluation tools only (depth_offline --pieces-list): replaces the rig the GPU geometry uses from the next Run() on. rig [4][4]
  // float = per camera centre x, y, z [m] and window azimuth [rad] (RigArray's layout). Copied asynchronously on the pipeline's stream
  // into the device rig buffer that the geometry kernels of every Run() (and of its CUDA graph) read, so pair frames, rectification and
  // merge follow it. The node never calls it (its rig is the calibration's, uploaded once in the constructor).
  void SetRig(const float rig[16]);

  // GPU preprocessing (recommended): the decoded fisheye images go to the GPU as they are and the blur + resampling into pieces runs
  // there. keep[k]: optional body mask of camera k (CV_8UC1, camera resolution, 0 = masked out). All four cameras must have the same
  // resolution.
  void EnableGpuPieces(const RigCalib& rig, const std::array<cv::Mat, 4>& keep);
  int image_width() const;
  int image_height() const;
  // Page-locked host buffer for the four decoded images [4, H, W, 3] (8 bit, BGR or RGB).
  uint8_t* AllocImages();
  Output RunImages(const uint8_t* images, bool bgr, F7Timing* timing = nullptr);

  // Diagnostics: copies an internal device buffer to the host. Names: "lr" (engine input, fp16 [8,112,144,48]), "disp", "occ",
  // "conf", "dr" (float32 [4,224,288]), "vl", "vr", "wr" (uint8 [4,224,288]), "logit", "x3" (engine outputs, float32); with the
  // refinement stage and refine_debug: "disp_net", "disp_ref" (float32 [4,224,288], disparity before / after the stage; "disp" itself
  // is snapped in place by the warp).
  // Note: buffers are read at the end of the last Run().
  bool Debug(const std::string& name, std::vector<uint8_t>* bytes);

  std::string Describe() const;
  bool UsesCudaGraph() const;

 private:
  Output RunAny(const uint8_t* host, bool images, bool bgr, F7Timing* timing);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ------------------------------------------------------------------------------------------------------------ CPU: cloud --
struct CloudOptions {
  float trust_min = 0.9f;     // keep points whose trust is at least this
  float range_min = 0.3f;     // [m] from the camera centre
  float range_max = 40.0f;
  int stride = 1;             // every stride-th window pixel in both directions
  bool keep_filled = false;   // also keep pixels filled from a neighbour (state 2; their trust is 0, so trust_min is ignored)
  // Round 36, the SAFE CLOUD: a pixel the network measured without trust (or that was only filled) gives a point all the same, at
  // the NEAREST trusted range found within safe_fill_radius window pixels of it (0 = off). A map that clears every direction
  // without points then keeps what the network is unsure about, next to the surface it may belong to.
  int safe_fill_radius = 0;
  // The fill rule. true: the nearest of the CONTINUATIONS of the surfaces around the pixel (along each of 8 window directions the
  // first trusted pixel, continued linearly back to the pixel with its slope to the trusted pixel 3 steps behind it, kept within
  // +-15 % of that first pixel). false: the largest trusted q in the square window as it is (test only: it pulls points in
  // front of slanted surfaces).
  bool safe_fill_continue = true;
};

class CloudBuilder {
 public:
  explicit CloudBuilder(const RigCalib& rig);
  // Appends x, y, z (float32) of camera cam's window to xyz; returns the number of points added.
  // safe_xyz (optional): the safe points among them, a second time (for a look at what the safe cloud added).
  size_t Append(int cam, const F7Pipeline::Output& out, const CloudOptions& opt, std::vector<float>* xyz, std::vector<float>* safe_xyz = nullptr) const;
  // Safe cloud: the safe values of the four windows computed in four threads, for the Append() calls of this set (one use each).
  // Without it Append() computes its own window. last_safe_points(): how many points of the last Append() calls were safe points.
  void PrepareSafe(const F7Pipeline::Output& out, const CloudOptions& opt) const;
  size_t last_safe_points() const { return last_safe_[0] + last_safe_[1] + last_safe_[2] + last_safe_[3]; }

 private:
  std::array<std::vector<float>, 4> rays_;  // [kWinH * kWinW * 3]
  std::array<std::array<float, 3>, 4> centre_;
  void ComputeSafe(int cam, const F7Pipeline::Output& out, const CloudOptions& opt) const;
  mutable std::array<std::vector<float>, 4> trusted_, safe_;   // safe cloud scratch, per window
  mutable std::array<bool, 4> safe_ready_ = {false, false, false, false};
  mutable std::array<size_t, 4> last_safe_ = {0, 0, 0, 0};
};

}  // namespace depth_estimation
