// The view that ~/get_camera_info reports when it is worked out from the calibration and the body masks (camera_info_vfov_deg 0).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "depth_estimation_ros2/direct_map.hpp"
#include "depth_estimation_ros2/rig_calibration.hpp"

namespace depth_estimation {

// One entry of ~/get_camera_info: a cone in which the node measures depth. A map builder takes a direction as seen when its angle to the axis
// is below vfov / 2 in the vertical plane through the axis and below hfov / 2 in the plane across it.
struct ViewCone {
  int index = 0;
  double centre[3] = {0, 0, 0};           // body frame [m]
  double azimuth = 0;                     // of the axis [rad]
  double tilt_deg = 0;                    // axis above the horizontal
  double hfov_deg = 0, vfov_deg = 0;      // full angles
};
// The directions (far away, body frame; every 0.5 deg of elevation and 1 deg of azimuth) that no pair measures. A direction counts as
// measured when both cameras of a pair see it (lens limit, picture border, body mask: the test of BuildPieceTable) and the grid of that pair
// holds it. keep as for BuildPieceTable (nullptr: no mask).
inline std::vector<std::array<double, 3>> BlindDirections(const RigCalib& rig, const std::array<const uint8_t*, 4>& keep) {
  constexpr double rad = f7::kPi / 180;
  auto sees = [&](int k, const double d[3]) {      // the test of BuildPieceTable
    const CameraCalib& c = rig.cam[k];
    double P[3], u, v, th;
    for (int a = 0; a < 3; ++a) P[a] = d[0] * c.R[0][a] + d[1] * c.R[1][a] + d[2] * c.R[2][a];
    ProjectFisheye(c, P, &u, &v, &th);
    if (!(th <= c.theta_limit && u >= 2 && u <= c.width - 3 && v >= 2 && v <= c.height - 3)) return false;
    return !keep[k] || keep[k][static_cast<size_t>(std::lrint(v)) * c.width + std::lrint(u)] != 0;
  };
  const auto frames = direct_map::PairFrames(rig, f7::kAlphaC);
  const double half_rows = 0.5 * f7::kGridH / f7::kPxdRows * rad, half_cols = 0.5 * 512 / f7::kPxdFine * rad;      // the grid with finer columns, the narrower one
  auto in_grid = [&](int p, const double d[3]) {
    double q[3];
    for (int i = 0; i < 3; ++i) q[i] = d[0] * frames[p].e[i][0] + d[1] * frames[p].e[i][1] + d[2] * frames[p].e[i][2];
    return std::fabs(std::atan2(q[2], q[1])) <= half_rows && std::fabs(std::asin(std::min(1.0, std::max(-1.0, q[0])))) <= half_cols;
  };
  std::vector<std::array<double, 3>> blind;
  for (int i = 0; i < 360; ++i)
    for (int j = 0; j < 360; ++j) {
      const double el = (-89.75 + 0.5 * i) * rad, az = (j + 0.5) * rad;
      const double d[3] = {std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)};
      bool measured = false;
      for (int p = 0; p < 4 && !measured; ++p) measured = in_grid(p, d) && sees(p, d) && sees((p + 1) % 4, d);
      if (!measured) blind.push_back({d[0], d[1], d[2]});
    }
  return blind;
}

// What the body masks hide: share [0..1] of the view that is measured without them, as solid angle. all: of the whole view; floor: of what lies
// 12 to 42 deg below the horizon (the floor inside 4 m at 1 to 3 m height, and low obstacles).
struct HiddenView {
  double all = 0, floor = 0;
};
inline HiddenView HiddenByMasks(const RigCalib& rig, const std::array<const uint8_t*, 4>& keep) {
  std::array<double, 2> lost{}, seen{};                                       // [whole view, floor band]
  const auto add = [](const std::vector<std::array<double, 3>>& dirs, double sign, std::array<double, 2>* sum) {
    for (const auto& d : dirs) {
      const double w = sign * std::hypot(d[0], d[1]), el = std::asin(d[2]) * 180 / f7::kPi;      // cos(elevation): the grid is closer near the poles
      (*sum)[0] += w;
      if (el > -42 && el < -12) (*sum)[1] += w;
    }
  };
  const auto without = BlindDirections(rig, {});
  add(BlindDirections(rig, keep), 1, &lost);
  add(without, -1, &lost);
  for (int i = 0; i < 360; ++i) {                                             // all directions of the grid ...
    const double el = -89.75 + 0.5 * i, w = 360 * std::cos(el * f7::kPi / 180);
    seen[0] += w;
    if (el > -42 && el < -12) seen[1] += w;
  }
  add(without, -1, &seen);                                                    // ... minus the blind ones
  const auto share = [&](int i) { return seen[i] > 0 ? std::max(0.0, lost[i] / seen[i]) : 0.0; };      // no "-0.0" from the rounding of the sums
  return {share(0), share(1)};
}

// The view worked out from the calibration, as 8 cones (two side by side per camera, 58 deg wide) or 4 (one per stereo pair (p, p + 1), its
// axis midway between the two cameras, 110 deg wide), each as high as possible without a blind direction (BlindDirections). A cone whose
// middle no pair measures is left out.
inline std::vector<ViewCone> MeasuredView(const RigCalib& rig, const std::array<const uint8_t*, 4>& keep, int cones) {
  if (cones != 4 && cones != 8) throw std::runtime_error("the reported view has 4 or 8 cones");
  constexpr double rad = f7::kPi / 180;
  const auto blind = BlindDirections(rig, keep);
  // Per cone: the blind directions within its width limit it from below and from above. The tilt of the axis enters the test of the width,
  // so tilt and limits are found together in a few rounds; the last limits are those of the tilt that is returned.
  std::vector<ViewCone> out;
  const double middle = f7::kElC / rad;
  for (int n = 0; n < cones; ++n) {
    ViewCone c;
    c.index = n;
    if (cones == 4) {
      const CameraCalib &a = rig.cam[n], &b = rig.cam[(n + 1) % 4];
      for (int i = 0; i < 3; ++i) c.centre[i] = 0.5 * (a.C[i] + b.C[i]);
      c.azimuth = a.azimuth + 0.5 * std::remainder(b.azimuth - a.azimuth, 2 * f7::kPi);
      c.hfov_deg = 110;
    } else {
      const CameraCalib& a = rig.cam[n / 2];
      for (int i = 0; i < 3; ++i) c.centre[i] = a.C[i];
      c.azimuth = a.azimuth + (n % 2 == 0 ? 25 : -25) * rad;
      c.hfov_deg = 58;
    }
    c.tilt_deg = middle;
    const double ca = std::cos(c.azimuth), sa = std::sin(c.azimuth);
    double lo = 0, hi = 0;
    for (int round = 0; round < 20; ++round) {
      const double ct = std::cos(c.tilt_deg * rad), st = std::sin(c.tilt_deg * rad);
      lo = -90; hi = 90;
      for (const auto& d : blind) {
        const double ahead = d[0] * ca + d[1] * sa, side = d[0] * sa - d[1] * ca, z = ct * ahead + st * d[2];
        if (z <= 0 || std::fabs(std::atan2(side, z)) >= 0.5 * c.hfov_deg * rad) continue;
        const double w = std::atan2(d[2], ahead) / rad;      // angle above the horizontal in the vertical plane through the axis
        if (w < middle) lo = std::max(lo, w); else hi = std::min(hi, w);
      }
      const double next = 0.5 * (lo + hi);
      if (std::fabs(next - c.tilt_deg) < 0.01 || round == 19) break;
      c.tilt_deg = next;
    }
    c.vfov_deg = 2 * std::min(hi - c.tilt_deg, c.tilt_deg - lo);
    if (c.vfov_deg > 1) out.push_back(c);
  }
  return out;
}

}  // namespace depth_estimation
