// Rig calibration (kalibr / OpenVINS camera chain, equidistant fisheye model) and the static lookup tables that turn the four
// fisheye images into the network's "sphere pieces" (equirectangular crops at 4.4 px/deg in the body frame).
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace depth_estimation {

// Geometry constants of the F7 network (body-fixed view B224). Not tunable: the network was trained for exactly these.
namespace f7 {
constexpr double kPi = 3.14159265358979323846;
constexpr double kPxd = 2.2;                         // output grid / windows, px per degree
constexpr double kPxdFine = 4.4;                     // network input, px per degree
constexpr double kElC = 8.0 * kPi / 180.0;           // window / piece row centre: +8 deg elevation in the body frame
constexpr double kAlphaC = 8.0 * kPi / 180.0;        // pair frames turned about their baseline by +8 deg
constexpr int kPieceH = 528, kPieceW = 920;          // 4.4 px/deg pieces: 120 x 208 deg (rounded up to multiples of 8)
constexpr int kWinH = 264, kWinW = 264;              // output windows per camera: 120 x 120 deg at 2.2 px/deg
constexpr int kGridH = 224, kGridW = 288;            // rectified grid of the network output
constexpr double kPxdRows = 2.2 * 256.0 / 288.0;     // grid rows, px per degree (1.9556)
constexpr double kK = 18.0;                          // q = kK / range [m]
constexpr double kPieceBlurSigma = 0.7;              // Gaussian pre-blur of the fisheye image, in fisheye pixels
}  // namespace f7

struct CameraCalib {
  double fx = 0, fy = 0, cx = 0, cy = 0;
  double k[4] = {0, 0, 0, 0};          // equidistant (Kannala-Brandt) radial coefficients
  double p1 = 0, p2 = 0, s = 0;        // optional non-radial lens terms (see docs/calibration_and_masks.md)
  int width = 0, height = 0;
  double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};  // camera -> body rotation
  double C[3] = {0, 0, 0};             // optical centre in the body frame [m]
  double theta_limit = 0;              // largest usable angle from the optical axis [rad]
  double azimuth = 0;                  // azimuth of the optical axis in the body frame [rad]
};

struct RigCalib {
  std::array<CameraCalib, 4> cam;
  std::string source;
};

struct CalibOptions {
  // Image-circle radius in units of the focal length, per camera (kalibr "theta_max" of the fleet's self-calibration). <= 0: use
  // fov_limit_deg instead.
  std::array<double, 4> theta_max = {0, 0, 0, 0};
  double fov_limit_deg = 103.0;        // half field of view used when theta_max is not given
  // Optional 4x4 row-major transform body <- calibration frame (the frame T_imu_cam refers to). Empty: identity.
  std::vector<double> body_from_calib;
  // Optional file with the non-radial lens terms "p1,p2,s;p1,p2,s;p1,p2,s;p1,p2,s": alone, or as an OV_NONRADIAL='...' line among
  // other KEY=VALUE lines (the flight_stiffness.env of a deployed VIO calibration).
  std::string lens_terms_file;
};

// Reads a kalibr-style chain: cam0..cam3 with intrinsics [fx, fy, cx, cy], distortion_coeffs [k1..k4] (distortion_model
// equidistant), resolution [w, h], and the extrinsics either as T_imu_cam (camera -> IMU/body, OpenVINS), T_cam_imu (its inverse,
// kalibr) or, without an IMU, T_cn_cnm1 (camera chain; cam0 is then placed with CalibOptions::body_from_calib).
RigCalib LoadRigCalibration(const std::string& yaml_path, const CalibOptions& opt);

// The file with the lens terms that belongs to a calibration: flight_stiffness.env or lens_terms.env in the folder of the calibration file, or "" (none there, or none in it).
std::string LensTermsBeside(const std::string& calibration_file);

// Equidistant projection with the non-radial terms: point in the camera frame -> pixel (u, v) and angle from the axis.
void ProjectFisheye(const CameraCalib& c, const double P[3], double* u, double* v, double* theta);

// One camera's piece table: for every piece pixel where to read the fisheye image (map_x, map_y, float32 [kPieceH x kPieceW])
// and whether the lens sees it (ok, uint8 0/1). keep: optional body mask in fisheye pixels (uint8, 0 = masked), size w x h.
struct PieceTable {
  std::vector<float> map_x, map_y;
  std::vector<uint8_t> ok;
};
PieceTable BuildPieceTable(const CameraCalib& c, const uint8_t* keep = nullptr);

// rig [4][4] float: camera centre (x, y, z) and window azimuth, the layout the kernels expect.
void RigArray(const RigCalib& rig, float out[16]);

// Unit ray of window pixel (row, col) of camera k in the body frame.
void WindowRay(const CameraCalib& c, int row, int col, float out[3]);

}  // namespace depth_estimation
