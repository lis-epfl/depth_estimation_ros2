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
  double refine_ms = 0;        // fine refinement stage (0 when it is off)
};

class F7Pipeline {
 public:
  struct Options {
    std::string engine_path;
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
    bool refine_debug = false; // with the stage: keep copies of the disparity before / after it (Debug names "disp_net", "disp_ref")
    // Constant added to the head's disparity (grid px) where it is > 0, before the refinement stage and the warp: corrects the TensorRT
    // engine's systematic offset against the network it was built from (shipped Orin engine: +0.0165, measured on the development sets;
    // round 23). 0 = off (output exactly as without it).
    float disp_offset = 0.f;
  };
  F7Pipeline(const Options& opt, const RigCalib& rig);
  ~F7Pipeline();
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
};

class CloudBuilder {
 public:
  explicit CloudBuilder(const RigCalib& rig);
  // Appends x, y, z (float32) of camera cam's window to xyz; returns the number of points added.
  size_t Append(int cam, const F7Pipeline::Output& out, const CloudOptions& opt, std::vector<float>* xyz) const;

 private:
  std::array<std::vector<float>, 4> rays_;  // [kWinH * kWinW * 3]
  std::array<std::array<float, 3>, 4> centre_;
};

}  // namespace depth_estimation
