// The ONE-STEP map of the rectified pair grid: grid position -> fisheye pixel, in double on the host.
// The pair frames are those of sph_fused.cu's sph_geo_kernel (levelled frame, pairs (k, k + 1), e2 outward, turned by alpha_c about e1);
// the fisheye position is ProjectFisheye of the grid direction = what "piece table at the piece position" gives, without the piece grid.
#pragma once
#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include "depth_estimation_ros2/rig_calibration.hpp"

namespace depth_estimation { namespace direct_map {

struct PairFrame {
  int cam[2];
  double e[3][3];   // e1, e2, e3 (turned by alpha_c)
  double b;
};

inline std::array<PairFrame, 4> PairFrames(const RigCalib& rig, double alpha_c) {
  std::array<PairFrame, 4> out;
  double c0[3] = {0, 0, 0};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 3; ++j) c0[j] += rig.cam[i].C[j] / 4;
  for (int p = 0; p < 4; ++p) {
    int a = p, b = (p + 1) & 3;
    double e1[3], e2[3], e3[3], n = 0;
    for (int j = 0; j < 3; ++j) { e1[j] = rig.cam[b].C[j] - rig.cam[a].C[j]; n += e1[j] * e1[j]; }
    n = std::sqrt(n);
    out[p].b = n;
    for (double& v : e1) v /= n;
    const double s = e1[2];
    e3[0] = -s * e1[0]; e3[1] = -s * e1[1]; e3[2] = 1 - s * e1[2];
    const double n3 = std::sqrt(e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
    for (double& v : e3) v /= n3;
    e2[0] = e3[1] * e1[2] - e3[2] * e1[1]; e2[1] = e3[2] * e1[0] - e3[0] * e1[2]; e2[2] = e3[0] * e1[1] - e3[1] * e1[0];
    double d = 0;
    for (int j = 0; j < 3; ++j) d += e2[j] * ((rig.cam[a].C[j] + rig.cam[b].C[j]) / 2 - c0[j]);
    if (d < 0) {
      std::swap(a, b);
      for (int j = 0; j < 3; ++j) { e1[j] = -e1[j]; e2[j] = -e2[j]; }
    }
    const double sa = std::sin(alpha_c), ca = std::cos(alpha_c);
    for (int j = 0; j < 3; ++j) { const double u2 = e2[j], u3 = e3[j]; e2[j] = ca * u2 + sa * u3; e3[j] = -sa * u2 + ca * u3; }
    out[p].cam[0] = a; out[p].cam[1] = b;
    for (int j = 0; j < 3; ++j) { out[p].e[0][j] = e1[j]; out[p].e[1][j] = e2[j]; out[p].e[2][j] = e3[j]; }
  }
  return out;
}

// fisheye pixel (u, v) of the grid position (row y, column x; pixel centres at integers) of view v = role * 4 + p on a grid of RH rows
// (rpxr_a px/rad) x RW columns (rpxr px/rad)
inline void GridToFisheye(const RigCalib& rig, const std::array<PairFrame, 4>& fr, int view, double y, double x, int RH, int RW, double rpxr,
                          double rpxr_a, double* u, double* v) {
  const PairFrame& F = fr[view & 3];
  const CameraCalib& c = rig.cam[F.cam[view >> 2]];
  const double phi = (x - (RW - 1) / 2.0) / rpxr, al = ((RH - 1) / 2.0 - y) / rpxr_a;
  double d[3], P[3], th;
  for (int j = 0; j < 3; ++j) d[j] = std::cos(phi) * (std::cos(al) * F.e[1][j] + std::sin(al) * F.e[2][j]) + std::sin(phi) * F.e[0][j];
  for (int a = 0; a < 3; ++a) P[a] = d[0] * c.R[0][a] + d[1] * c.R[1][a] + d[2] * c.R[2][a];   // body -> camera
  depth_estimation::ProjectFisheye(c, P, u, v, &th);
}

// control points at the corners of cells of CY rows x CX columns: [8][NCY + 1][NCX + 1] (u, v)
inline std::vector<float> ControlPoints(const RigCalib& rig, int RH, int RW, double rpxr, double rpxr_a, int CY, int CX) {
  const auto fr = PairFrames(rig, f7::kAlphaC);
  const int ny = RH / CY + 1, nx = RW / CX + 1;
  std::vector<float> t(static_cast<size_t>(8) * ny * nx * 2);
  for (int w = 0; w < 8; ++w)
    for (int i = 0; i < ny; ++i)
      for (int j = 0; j < nx; ++j) {
        double u, v;
        GridToFisheye(rig, fr, w, i * CY - 0.5, j * CX - 0.5, RH, RW, rpxr, rpxr_a, &u, &v);
        float* o = &t[((static_cast<size_t>(w) * ny + i) * nx + j) * 2];
        o[0] = static_cast<float>(u); o[1] = static_cast<float>(v);
      }
  return t;
}
} }  // namespace depth_estimation::direct_map
