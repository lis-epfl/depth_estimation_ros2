// The F7 omnidirectional depth pipeline without ROS: fisheye images -> sphere pieces (CPU) -> rectification, TensorRT engine,
// head, warp and merge (GPU) -> inverse range, state and trust on four 120 x 120 deg windows -> points in the body frame.
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "depth_estimation_ros2/fast_jpeg.hpp"
#include "depth_estimation_ros2/own_or_fill.hpp"
#include "depth_estimation_ros2/sure_or_safe.hpp"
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

// ------------------------------------------------------------------------------------------ camera images for the GPU --
// The packed image that the GPU preprocessing reads, BGR (channels 3) or BGRA (channels 4, the fast engine), into dst. Both functions may
// run in threads that live for one image only. cv::cvtColor may not: OpenCV keeps about 800 bytes for every thread that has called one of
// its parallel functions until the process ends.
void PackImage(const cv::Mat& image, PiecePreprocessor::Encoding enc, int channels, uint8_t* dst);
// "", or why a compressed image is not whole: empty, or a JPEG / PNG without its end marker. The decoders fill the rows that are missing in a file
// that was cut off, and report nothing. (Damage inside the picture data cannot be told: OpenCV does not pass the decoder's warnings on.)
std::string IncompleteImage(const uint8_t* data, size_t bytes);
// PackImage from a compressed image, which must be whole and have W x H pixels. scratch (channels 4 only): an image that the caller keeps for this camera.
// Returns "", or what is wrong with the image; then dst is not to be used.
std::string DecodeImage(const uint8_t* data, size_t bytes, int W, int H, int channels, cv::Mat* scratch, uint8_t* dst);
// The same for BGRA with the fast decoder (fast_jpeg.hpp; helper: its second thread, may be null) first: the same pixels and the same refusals, sooner.
std::string DecodeImageFast(FastJpeg* jpeg, const FastJpeg::Helper& helper, const uint8_t* data, size_t bytes, int W, int H, cv::Mat* scratch, uint8_t* dst);
// Does the fast decoder give OpenCV's pixels here, bit for bit, for a W x H picture in the cameras' form, as a whole and with only these blocks
// (FastJpeg::Only) of it? "" = yes, else what is wrong.
std::string CheckFastJpeg(int W, int H, const std::vector<std::vector<uint8_t>>& parts = {});

// ---------------------------------------------------------------------------------------------------------- GPU pipeline --
struct F7Timing {
  double upload_ms = 0, pieces_ms = 0, rectify_ms = 0, engine_ms = 0, head_ms = 0, warp_ms = 0, merge_ms = 0, download_ms = 0, total_ms = 0;
  double refine_ms = 0;        // fine refinement stage (0 when it is off; refinement 4: with its second pass and band-stop)
  double side_ms = 0;          // refinement 4: protection detector + side choice after the head (0 when off)
  int look_pair = -1, look_row = 0;   // where the second look of this set was (pair, first native row); -1: none, or its readings were not used
  double broken = 0;           // direct form: share (0..1) of the network's output with numbers that are not finite (a sound run: 0)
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
    // The rows of its pictures are not an option: an engine for 512, 576 or 640 rows over the same view (instead of 448: more rows per degree, things that
    // run along the baseline are seen better) says so itself. Its answer is brought back to 224 rows directly behind the head (nearest trusted value,
    // else the most trusted one); everything behind it stays as it is.
    bool gate = true;          // gated hard selection in the head
    float safe_share = 0.f;    // networks with two values per cell: 0.1 = the trust of an uncertain pixel (below 0.7) says instead where the ray may end safely (direct_stages.h, ds_head2); 0 = off
    float fair_trust = 0.f;    // with it: an uncertain pixel of at least this trust may mark an obstacle together with its neighbours (sure_or_safe.hpp); the node: 0.5, more likely right than wrong
    float gate_ratio = 1.5f, gate_diff = 1.0f, gate_live = 1e-3f;
    bool blend = true;         // weighted merge of the two runs of a camera
    int fill_radius = 3;       // coverage fill radius in window pixels (0 = off)
    bool stage_timing = false; // synchronise after every stage to time it (slower; diagnostics only)
    bool cuda_graph = true;    // replay the GPU stages as one CUDA graph (less launch overhead; off: launch them one by one)
    // Optional learned fine refinement stage (src/fine_refine.cu): weights file made by scripts/export_refine.py. It refines the
    // disparity of the 4 runs on the native 4.4 px/deg image pair after the head, before the warp. Empty = off (the pipeline is then
    // exactly the one without the stage).
    std::string refine_model;
    // Set by ApplyMode when refine_model was "auto" or empty: the stage follows the engine. SetFast then takes the stage that was trained
    // behind the fast engine's network (refine_auto_dir/f7_refine_r37c2b.frf) in place of f7_refine_r26_fast.frf.
    bool refine_auto = false;
    std::string refine_auto_dir;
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
    // Round 34, REFINEMENT 4 (docs/how_it_works.md; round 33's C7): the learned side choice at the head, a .fsc file from scripts/export_side.py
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
    // Round 37, the FAST FORM (docs/engines.md; SetFast() switches both parts on):
    // engine_ops: the engine contains the network's own CUDA kernels as TensorRT plugins, so libdepth_engine_ops.so is loaded first
    // (engine_ops.hpp; engine_ops_file "" = its default place).
    bool engine_ops = false;
    std::string engine_ops_file;
    // direct: the DIRECT form of the stages around the engine (src/direct_stages.cu), for the network at twice the column rate (hx 2,
    // grid_w 512) in the modes f7 and refine: one kernel samples the raw camera images straight onto the network's input and the refinement
    // stage's grey pair (no blurred image, no pieces, one rectification), the grid is the network's window (224 x 256), the head and the
    // column choice are one kernel, the merge uses a precomputed lookup and writes to host memory. Camera input only (EnableGpuPieces +
    // RunImages with 4-channel BGRA images: image_channels()); the rig is fixed (no SetRig). The engine may take the pair at twice the
    // column rate (input_lr [8,48,112,256], as the standard one) or at the native rate ([8,24,112,256]), may have the left half of its
    // input as a second input input_l (bound to the same memory), and may give the logits as fp16 HWC8.
    bool direct = false;
    // An engine may also start BEHIND THE STEM (inputs stem_<checksum of the .stm file> and guide_<the same>): the stem and the head's
    // guide convolution then run as CUDA kernels (src/stem_kernel.cu) with the weights of this .stm file ("" = <engine without .plan>.stm).
    std::string stem_model;
  };
  F7Pipeline(const Options& opt, const RigCalib& rig);
  ~F7Pipeline();

  // Round 34: the three depth MODES (docs/how_it_works.md; ROS parameter / launch argument depth_mode):
  //   "f7"      the network alone (no refinement stage)
  //   "refine"  + the refinement stage refine_model (default "auto": models/f7_refine_r26_fast.frf with a standard engine,
  //             models/f7_refine_r37c2b.frf with the fast one; refine_model / refine_model2 /
  //             protect_model as given)
  //   "refine4" refinement 4: the t6s engine (EngineFileForMode), the stage models/f7_refine_r28_xsm65_p1.frf with the protection
  //             detector models/f7_protect_r30.fpd and the side choice models/f7_side_r33.fsc, the second smoothing pass (tau 0.15),
  //             the band-stop and the same-surface window lookup (ratio 1.1); its files and settings are fixed (overridden here).
  // ApplyMode sets the options of the mode (model files in models_dir); false + *err for an unknown mode.
  static bool ApplyMode(Options* o, const std::string& mode, const std::string& models_dir, std::string* err);
  // The engine file of a mode in models/: "<network>_b224_s2d.plan" (f7, refine), "<network>_b224_s2d_t6s.plan" (refine4).
  // `network` = which version of the network (ROS parameter / launch argument network): "f7" (synthetic training only), "f8" (trained with real
  // images), "f9" (trained further, with zeros in 26 layers and 8-bit numbers throughout) or "f10" (pictures of 576 rows, two values with a probability per
  // cell, the two pictures compared at the values: pair_align.h). f7 and f8 are standard TensorRT engines; f9 and f10 exist as fast engines only
  // (FastEngineFile), so for them the file named here is the one of f8: it takes over where they cannot run.
  static std::string EngineFileForMode(const std::string& mode, const std::string& network = "f7");
  static bool KnownNetwork(const std::string& network) { return network == "f7" || network == "f8" || IsFastNetwork(network); }
  static bool IsFastNetwork(const std::string& network) { return network == "f9" || network == "f10"; }
  // Round 37, the fast form: networks f9 and f10. FastEngineFile: their engine file in models/ ("" = there is none for this network, mode and column rate);
  // IsFastEngineFile: the name of a file says that it is one (*_ops.plan). WhyNotFast: "" if the fast form can run these options, else
  // what it does not support, in words. SetFast switches it on.
  // second_look (docs/how_it_works.md): the engine for five pairs per run; the pipeline sees in the engine how many it takes.
  static std::string FastEngineFile(const std::string& mode, const std::string& network, double columns, bool second_look = false);
  static bool IsFastEngineFile(const std::string& file);
  static std::string FastNetworkOf(const std::string& file);      // "f10" if the name of a fast engine's file begins with f10_, else "f9"
  static std::string WhyNotFast(const Options& o);
  static void SetFast(Options* o, const std::string& engine_path);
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
  int image_channels() const;      // 3 (BGR / RGB), or 4 (BGRA) in the direct form
  // Page-locked host buffer for the four decoded images [4, H, W, image_channels()] (8 bit; BGR or RGB, in the direct form BGRA).
  uint8_t* AllocImages();
  Output RunImages(const uint8_t* images, bool bgr, F7Timing* timing = nullptr);
  // Direct form: the blocks of 16 x 16 pixels of camera `cam`'s image that the network's input is made of ([H / 16][W / 16], 0 = this block is not looked at:
  // outside the pairs' views, the lens limit or the body mask).
  const std::vector<uint8_t>& ReadBlocks(int cam) const;
  // Proves it on this machine: two runs on noise that differ in all the other blocks must have the same input, bit for bit. images: a buffer of AllocImages()
  // (black afterwards). "" = proved.
  std::string CheckReadBlocks(uint8_t* images);

  // Diagnostics: copies an internal device buffer to the host. Names: "lr" (engine input, fp16 [8,112,144,48]), "disp", "occ",
  // "conf", "dr" (float32 [4,224,288]), "vl", "vr", "wr" (uint8 [4,224,288]), "logit", "x3" (engine outputs, float32); with the
  // refinement stage and refine_debug: "disp_net", "disp_ref" (float32 [4,224,288], disparity before / after the stage; "disp" itself
  // is snapped in place by the warp).
  // Note: buffers are read at the end of the last Run().
  bool Debug(const std::string& name, std::vector<uint8_t>* bytes);

  std::string Describe() const;
  // The engine gives every value a probability (two values per cell): with Options::safe_share the trust of an uncertain pixel says where its ray may end (sure_or_safe.hpp)
  bool Probabilities() const;
  bool UsesCudaGraph() const;

  // Round 37, checks of the network's output.
  // SelfTest (direct form, after EnableGpuPieces), two parts. The engine, its kernels, the head and the refinement stage measure four made-up
  // image pairs of known disparity, a nearer square in each. Then the whole path runs on camera pictures of a made-up room, drawn with the rig's
  // calibration: the network's input must be what the calibration and the pictures give (colours reach 0 and 255), the points must lie on
  // the walls. "" = passed (*report: the numbers for the log), else what is wrong: an engine, a graph, a kernel library or weights that do
  // not belong together, a wrong sampling of the images, or a GPU that computes wrongly. The first AllocImages() is part of it (its buffer is handed out by the next call).
  std::string SelfTest(std::string* report);
  // The share (0..1) of an output that a failing GPU or engine spoilt. The stages behind the network turn numbers that are not finite into
  // "no value, no trust"; the direct form counts them where they appear (t.broken). The standard form cannot tell them from the far sky next
  // to an edge, which looks the same (up to 0.4 % of the pixels): there only an output counts that is like this at more than half of its pixels.
  static double BrokenShare(const Output& out, const F7Timing& t);
  // The same from counts per camera window (0..3), which may be made in several threads: pixels with a measured value, those with numbers that are not
  // finite, those with value and trust 0, and those trusted at least trust_min.
  struct Counts {
    int measured = 0, broken = 0, empty = 0, trusted = 0;
  };
  static Counts Count(const Output& out, int window, float trust_min);
  static double BrokenShare(const std::array<Counts, 4>& windows, const F7Timing& t);

 private:
  Output RunAny(const uint8_t* host, bool images, bool bgr, F7Timing* timing);
  void EnableDirect(const RigCalib& rig, const std::array<cv::Mat, 4>& keep);
  Output RunDirect(const uint8_t* host, F7Timing* timing);
  std::string CameraTest(std::string* report);
  void* DirectNetwork(const std::function<void(double*)>& mark, F7Timing* T);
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
  // Own reading or safe value, decided per pixel by what lies around it instead of by one trust limit (own_or_fill.hpp). With the
  // safe cloud only; surface, base and radius of the rule are taken from trust_min and safe_fill_radius. false: the rule of round 36.
  bool own_rule = false;
  OwnRule rule;
  // Networks that give every value a probability (F7Pipeline::Probabilities(), Options::safe_share > 0): the network says itself where an uncertain ray may end (sure_or_safe.hpp).
  // Takes the place of own_rule and of the fill rules; with the safe cloud only, safe_fill_radius is its SureRule::hole. Its stops are sparse points.
  bool sure_rule = false;
  SureRule sure;
  // SPARSE safe points (own_rule only). The fleet's map builder stops a clearing ray at a voxel with one point and marks a voxel as occupied
  // from ten points on. A point that is only there because the network is unsure should do the first, not the second: of the points named
  // here at most one per cell of sparse_cell metres (body frame, the four windows together) is kept; 0 = off (all of them).
  float sparse_cell = 0.f;    // [m]
  float sparse_trust = 1.f;   // uncertain own readings (use 4 and 5) below this trust; 1 = all of them
  float stop_factor = 1.f;    // such a thinned point inside rule.near_range stands at this share of the distance read: in rooms with blank walls every fourth to fifth of these
                              // readings is too FAR, behind the true surface it would let the ray through, and a point that marks no obstacle may stand nearer at no cost
  // A thinned point at the nearest continuation of the surfaces around where the pixel's point stands behind it: a safe value that the straight condition keeps back, or an own reading that only a
  // lowered limit accepts (own_or_fill.hpp, front). With it no ray of the map ends more than 0.1 m farther away than with one trust limit
  // for every pixel (measured for surfaces inside 4 m: at most one in 5,000 does; farther out 2 % of the distance are allowed)
  bool front_stops = false;
  float front_gap = 0.1f;     // [m] only where it lies at least this much nearer (half a voxel of the map; for own readings rule.guard_gap as well)
  bool sparse_edge = true;    // safe values in place of a trusted reading beside a nearer surface (use 7). All of them would thicken every edge by 1 - 2 pixels: on December flights
                              // 25 % more false voxels per cloud; as single points they end the ray as well
  bool sparse_weak = false;   // safe values that rest on little (use 3)
  bool sparse_fill = false;   // all safe values (use 2 and 3)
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
  // The most points that a window can give: with own_rule a pixel can have two (its safe value and an uncertain reading in front of it)
  static constexpr size_t kMost = 2 * static_cast<size_t>(f7::kWinH) * f7::kWinW;
  // The same points as Append() into memory of the caller (xyz, and safe_xyz unless null: room for kMost points each), for one thread per
  // window: calls for different windows may run at the same time. Then Thin(), if there are sparse points.
  size_t Window(int cam, const F7Pipeline::Output& out, const CloudOptions& opt, float* xyz, float* safe_xyz = nullptr, size_t* safe_points = nullptr) const;
  // Sparse points (CloudOptions::sparse_cell) after the four Window() calls of a set, in one thread because the windows share the cells: takes those out whose cell already has
  // one. xyz, safe_xyz (null: none): where Window() wrote the windows' points; points, safe_points: how many there are, before and after. What stays keeps its order.
  void Thin(const CloudOptions& opt, const std::array<float*, 4>& xyz, const std::array<float*, 4>& safe_xyz, std::array<size_t, 4>* points, std::array<size_t, 4>* safe_points) const;
  // For the cloud of a map's voxels (map_cloud.hpp), after the four Window() calls of a set and IN PLACE OF Thin(): the sparse points (the points that are only there to end a ray) leave the
  // windows and are appended to stops (x y z), all of them; what stays in the windows are the readings that may mark. points: how many there are, before and after. Needs sparse_cell > 0
  // in the Window() calls (else nothing is sparse). The safe points of Window() (safe_xyz) are not kept in step.
  void Split(const std::array<float*, 4>& xyz, std::array<size_t, 4>* points, std::vector<float>* stops) const;
  size_t last_safe_points() const { return last_safe_[0] + last_safe_[1] + last_safe_[2] + last_safe_[3]; }

 private:
  std::array<std::vector<float>, 4> rays_;  // [kWinH * kWinW * 3]
  std::array<std::array<float, 3>, 4> centre_;
  void ComputeSafe(int cam, const F7Pipeline::Output& out, const CloudOptions& opt) const;
  size_t Points(int cam, const F7Pipeline::Output& out, const CloudOptions& opt, float* xyz, float* safe_xyz) const;
  size_t RulePoints(int cam, const F7Pipeline::Output& out, const CloudOptions& opt, float* xyz, float* safe_xyz) const;   // Points() with own_rule
  mutable std::array<std::vector<float>, 4> trusted_, safe_;   // safe cloud scratch, per window
  mutable std::array<std::vector<uint8_t>, 4> use_;            // own_rule: what the pixel's point is (own_or_fill.hpp)
  mutable std::array<std::vector<float>, 4> around_, front_;   // own_rule: scratch of OwnOrFill; its points in front of a safe value (front_stops). sure_rule: the stops
  mutable std::array<std::array<std::vector<float>, 3>, 4> work_;   // sure_rule: scratch of SureOrSafe
  mutable std::array<std::vector<uint8_t>, 4> from_;
  struct Sparse { uint32_t at, safe; };                         // a point to be thinned: its place among the window's points and among its safe points
  mutable std::array<std::vector<Sparse>, 4> sparse_;
  void ThinWindow(int cam, const CloudOptions& opt, float* xyz, float* safe_xyz, size_t* points) const;
  bool CellTaken(float x, float y, float z, float cell) const;   // sparse safe points: true if this set already has a sparse point in the cell
  void EmptyCells() const;
  mutable std::vector<uint8_t> cell_;                            // one byte per cell of a box of +-6 x 6 x 3 m around the body (outside: every point stays)
  mutable std::vector<size_t> cell_list_;                        // the cells in use, to empty them again
  mutable std::array<bool, 4> safe_ready_ = {false, false, false, false};
  mutable std::array<size_t, 4> last_safe_ = {0, 0, 0, 0};
};

}  // namespace depth_estimation
