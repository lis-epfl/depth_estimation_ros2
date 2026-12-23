#include "depth_estimation_ros2/calibration_watch.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace depth_estimation {
namespace {

constexpr double kDeg = 180.0 / f7::kPi;
constexpr double kPxC = f7::kPxdFine * kDeg;            // px per rad along the baseline ...
constexpr double kPxR = 2 * f7::kPxdRows * kDeg;        // ... and across it (rows)

// Solves the symmetric positive definite system A x = b of size n (row by row in A, only the lower triangle is read; both are overwritten). false: it is not.
bool Solve(double* A, double* b, int n) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = A[i * n + j];
      for (int k = 0; k < j; ++k) s -= A[i * n + k] * A[j * n + k];
      if (i == j) {
        if (!(s > 0)) return false;
        A[i * n + i] = std::sqrt(s);
      } else {
        A[i * n + j] = s / A[j * n + j];
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < i; ++k) b[i] -= A[i * n + k] * b[k];
    b[i] /= A[i * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    for (int k = i + 1; k < n; ++k) b[i] -= A[k * n + i] * b[k];
    b[i] /= A[i * n + i];
  }
  return true;
}

// The middle one of the absolute values
double MedianSize(const std::vector<double>& v) {
  if (v.empty()) return 0;
  std::vector<double> a(v.size());
  std::transform(v.begin(), v.end(), a.begin(), [](double x) { return std::fabs(x); });
  std::nth_element(a.begin(), a.begin() + a.size() / 2, a.end());
  return a[a.size() / 2];
}

// The change of a direction's row angle when the camera is turned by a small w (body frame): d(al) = J . w. The direction is (phi, al) of the pair frame F.
void RowJacobian(const direct_map::PairFrame& F, double phi, double al, double J[3]) {
  const double t = std::tan(phi), a = -t * std::cos(al), b = -t * std::sin(al);
  for (int j = 0; j < 3; ++j) J[j] = F.e[0][j] + a * F.e[1][j] + b * F.e[2][j];
}

// The same for the angle along the baseline: d(phi) = J . w
void BaselineJacobian(const direct_map::PairFrame& F, double al, double J[3]) {
  for (int j = 0; j < 3; ++j) J[j] = std::sin(al) * F.e[1][j] - std::cos(al) * F.e[2][j];
}

// Least squares of e + J x = 0 for the unknowns first .. first + n - 1: at first with all matches (a camera that sits degrees off is found too), then without those far
// off (more than 2.5 times the scatter). prior: inverse variances [n x n] (keeps what the rows cannot see near 0). Returns the scatter; r: what is left of e.
template <class R>
double RobustFit(const std::vector<R>& rows, int first, int n, const std::vector<double>& prior, double* x, std::vector<double>* left = nullptr, int steps = 13) {
  std::fill(x, x + n, 0.0);
  std::vector<double> r(rows.size()), A(static_cast<size_t>(n) * n), b(n);
  double scale = 1e-5;
  for (int it = 0; it <= steps; ++it) {
    for (size_t i = 0; i < rows.size(); ++i) {
      double v = rows[i].e;
      for (int k = 0; k < n; ++k) v += rows[i].J[first + k] * x[k];
      r[i] = v;
    }
    scale = std::max(1.4826 * MedianSize(r), 1e-5);
    if (it == steps) break;
    const double reach = it == 0 ? 1e9 : 2.5 * scale * (it < 4 ? 2.0 : 1.0), is2 = 1.0 / (scale * scale);
    A = prior;
    std::fill(b.begin(), b.end(), 0.0);
    for (size_t i = 0; i < rows.size(); ++i) {
      const double u = r[i] / reach;
      if (std::fabs(u) >= 1) continue;
      const double w = (1 - u * u) * (1 - u * u) * is2;
      const double* J = rows[i].J.data() + first;
      for (int k = 0; k < n; ++k) {
        const double wj = w * J[k];
        b[k] -= wj * rows[i].e;
        for (int l = 0; l <= k; ++l) A[k * n + l] += wj * J[l];
      }
    }
    if (!Solve(A.data(), b.data(), n)) break;
    std::copy(b.begin(), b.end(), x);
  }
  if (left) *left = r;
  return scale;
}

// Two kinds of such equations together, each with a scatter of its own (at least `least`). what[k]: what is left of kind k in units of its scatter.
template <class R>
void RobustFit(const std::array<const std::vector<R>*, 2>& kind, const std::array<double, 2>& least, const std::vector<double>& prior, double* x, std::array<double, 2>* scatter) {
  std::fill(x, x + 12, 0.0);
  std::vector<double> A(144), b(12), r;
  for (int it = 0; it <= 12; ++it) {
    A = prior;
    std::fill(b.begin(), b.end(), 0.0);
    for (int k = 0; k < 2; ++k) {
      const std::vector<R>& rows = *kind[k];
      r.resize(rows.size());
      for (size_t i = 0; i < rows.size(); ++i) {
        r[i] = rows[i].e;
        for (int j = 0; j < 12; ++j) r[i] += rows[i].J[j] * x[j];
      }
      const double scale = (*scatter)[k] = std::max(1.4826 * MedianSize(r), least[k]), reach = 2.5 * scale * (it < 4 ? 2.0 : 1.0);
      for (size_t i = 0; i < rows.size(); ++i) {
        const double u = r[i] / reach;
        if (std::fabs(u) >= 1) continue;
        const double w = (1 - u * u) * (1 - u * u) / (scale * scale);
        for (int j = 0; j < 12; ++j) {
          const double wj = w * rows[i].J[j];
          b[j] -= wj * rows[i].e;
          for (int l = 0; l <= j; ++l) A[j * 12 + l] += wj * rows[i].J[l];
        }
      }
    }
    if (it == 12 || !Solve(A.data(), b.data(), 12)) break;
    std::copy(b.begin(), b.end(), x);
  }
}

constexpr double kOne = kDeg * kDeg;                    // a camera's turn is expected within 1 deg (inverse variance)
// The prior of the four turns: a turn of all four cameras together moves nothing or hardly anything, it is held near 0
std::vector<double> TurnsPrior() {
  constexpr double common = kDeg * kDeg / (0.02 * 0.02) / 16;
  std::vector<double> prior(144, 0.0);
  for (int i = 0; i < 12; ++i)
    for (int j = 0; j < 12; ++j) prior[i * 12 + j] = (i == j ? kOne : 0.0) + (i % 3 == j % 3 ? common : 0.0);
  return prior;
}

// The nodes of a row map around a place, and their shares
void Nodes(double phi, double al, int at[4], double w[4]) {
  constexpr int N = RowMap::kN;
  const double fx = std::min(std::max((phi * kDeg + 56.0) / 14.0, 0.0), N - 1.001), fy = std::min(std::max((al * kDeg + 56.0) / 14.0, 0.0), N - 1.001);
  const int x = static_cast<int>(fx), y = static_cast<int>(fy);
  const double ax = fx - x, ay = fy - y;
  at[0] = y * N + x; at[1] = at[0] + 1; at[2] = at[0] + N; at[3] = at[2] + 1;
  w[0] = (1 - ax) * (1 - ay); w[1] = ax * (1 - ay); w[2] = (1 - ax) * ay; w[3] = ax * ay;
}

constexpr double kMapSupport = 4.0;                     // matches around a place of the row map, from which on it counts

}  // namespace

// One match in the fit: row difference e (right minus left), and its change with the turns of the four cameras; D: that of the disparity (left minus right). For a place seen by
// three cameras: the difference of the inverse distances from its two pairs times the baseline, in rad, and its change
struct CalibrationWatch::Row {
  double e = 0;
  std::array<double, 12> J{}, D{};
};

// ------------------------------------------------------------------------------------------------------------ row map --
std::string RowMap::Save(const std::string& file, const std::string& calibration_file) const {
  const std::string part = file + ".part";
  {
    std::ofstream f(part);
    if (!f) return "cannot write " + part;
    f << "# Row map (depth_estimation_ros2, docs/calibration_and_masks.md): the row differences between neighbouring cameras that this calibration left on the flight it was\n"
         "# compared with, in degrees. It belongs to the calibration with the checksum 'rig' only. Made by the node (calibration_alarm_write_map) or by depth_offline.\n";
    f << "row_map: 1\ncalibration_file: \"" << calibration_file << "\"\nrig: \"" << rig << "\"\nmatches: " << matches << "\nsets: " << sets << "\n";
    for (const auto* v : {&deg, &support}) {
      f << (v == &deg ? "deg:\n" : "support:\n");
      for (const auto& pair : *v) {
        f << "  - [";
        for (int i = 0; i < kNodes; ++i) {
          char s[32];
          std::snprintf(s, sizeof s, v == &deg ? "%s%.5f" : "%s%.1f", i ? ", " : "", pair[i]);
          f << s;
        }
        f << "]\n";
      }
    }
    f.flush();
    if (!f) return "cannot write " + part;
  }
  if (std::rename(part.c_str(), file.c_str()) != 0) return "cannot write " + file;
  return "";
}

std::string RowMap::Load(const std::string& file) {
  try {
    const YAML::Node n = YAML::LoadFile(file);
    if (!n.IsMap() || !n["row_map"] || n["row_map"].as<int>() != 1) return file + " is not a row map of this version";
    RowMap m;
    m.rig = n["rig"].as<std::string>();
    m.matches = n["matches"].as<int>();
    m.sets = n["sets"].as<int>();
    for (int p = 0; p < 4; ++p) {
      const auto d = n["deg"][p].as<std::vector<double>>(), s = n["support"][p].as<std::vector<double>>();
      if (d.size() != kNodes || s.size() != kNodes) return file + ": a row map has 4 x " + std::to_string(kNodes) + " numbers";
      for (int i = 0; i < kNodes; ++i) {
        if (!std::isfinite(d[i]) || !std::isfinite(s[i]) || std::fabs(d[i]) > 10) return file + ": impossible numbers";
        m.deg[p][i] = d[i];
        m.support[p][i] = s[i];
      }
    }
    if (m.rig.empty()) return file + ": no checksum of a calibration";
    *this = m;
    return "";
  } catch (const std::exception& e) {
    return file + ": " + e.what();
  }
}

// -------------------------------------------------------------------------------------------------------------- watch --
CalibrationWatch::CalibrationWatch(const RigCalib& rig, const std::array<cv::Mat, 4>& keep, const Options& opt)
    : rig_(rig), opt_(opt), frames_(direct_map::PairFrames(rig, f7::kAlphaC)), random_(opt.seed ? opt.seed : 1), random3_(random_) {
  opt_.rows = std::min(std::max(opt_.rows, 1), kMostRows);
  opt_.places = std::max(opt_.places, 4);
  opt_.tries = std::max(opt_.tries, 1);
  for (int k = 0; k < 4; ++k) {
    const CameraCalib& c = rig_.cam[k];
    if (c.width != rig_.cam[0].width || c.height != rig_.cam[0].height) throw std::runtime_error("the four cameras must have the same resolution");
    keep_[k].assign(static_cast<size_t>(c.width) * c.height, 255);
    if (keep[k].empty()) continue;
    if (keep[k].cols != c.width || keep[k].rows != c.height || keep[k].type() != CV_8UC1) throw std::runtime_error("the body mask of camera " + std::to_string(k) + " has another size than its pictures");
    // tighter by what a sample reads around its place
    cv::Mat tight, bin = keep[k] > 0;
    cv::erode(bin, tight, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7)), cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(255));
    for (int y = 0; y < c.height; ++y) std::memcpy(&keep_[k][static_cast<size_t>(y) * c.width], tight.ptr(y), c.width);
  }
  as_left_.fill(-1);
  as_right_.fill(-1);
  for (int p = 0; p < 4; ++p) {
    as_left_[frames_[p].cam[0]] = p;
    as_right_[frames_[p].cam[1]] = p;
  }
  for (int k = 0; k < 4; ++k) {
    strip_[k] = {kW, -1};
    if (as_left_[k] < 0 || as_right_[k] < 0) continue;                         // (cameras that do not stand in a ring)
    int x2, y2;
    for (int y = 0; y < kH; y += 4)
      for (int x = 0; x < kW; ++x)
        if (SeenByBoth(k, x, y, &x2, &y2)) strip_[k] = {std::min(strip_[k][0], x), std::max(strip_[k][1], x)};
  }
}

uint32_t CalibrationWatch::Random(uint32_t* state) {
  uint32_t& r = *state;
  r ^= r << 13;
  r ^= r >> 17;
  r ^= r << 5;
  return r;
}

// A piece of the rectified picture of one camera of a pair (role 0 left, 1 right): columns x0 .. x0 + nx - 1, rows y0 .. y0 + ny - 1 of the grid the network's input has at
// its native resolution, grey 0 .. 255. The places in the fisheye picture are exact at every sixth pixel and interpolated in between (to 0.02 px), a sample is the mean of the same four
// bilinear ones as in direct_stages.cu (taps 4), or one bilinear one (taps 1). false: a part of it lies outside the grid, the picture, the lens limit or the body mask.
bool CalibrationWatch::Cut(int pair, int role, int x0, int y0, int nx, int ny, const uint8_t* images, int ch, int taps, float* out) const {
  constexpr int kStep = 6, kMost = 9;
  const int mx = (nx - 2) / kStep + 2, my = (ny - 2) / kStep + 2;
  if (x0 < 0 || y0 < 0 || x0 + nx > kW || y0 + ny > kH || mx > kMost || my > kMost) return false;
  const direct_map::PairFrame& F = frames_[pair];
  const int cam = F.cam[role];
  const CameraCalib& c = rig_.cam[cam];
  float U[kMost][kMost], V[kMost][kMost];
  for (int j = 0; j < my; ++j) {
    const double al = ((kH - 1) / 2.0 - (y0 + j * kStep)) / kPxR, ca = std::cos(al), sa = std::sin(al);
    for (int i = 0; i < mx; ++i) {
      const double phi = (x0 + i * kStep - (kW - 1) / 2.0) / kPxC, cp = std::cos(phi), sp = std::sin(phi);
      double d[3], P[3], u, v, th;
      for (int k = 0; k < 3; ++k) d[k] = cp * (ca * F.e[1][k] + sa * F.e[2][k]) + sp * F.e[0][k];
      for (int a = 0; a < 3; ++a) P[a] = d[0] * c.R[0][a] + d[1] * c.R[1][a] + d[2] * c.R[2][a];
      ProjectFisheye(c, P, &u, &v, &th);
      if (!(th <= c.theta_limit && u >= 4 && u <= c.width - 6 && v >= 4 && v <= c.height - 6)) return false;
      U[j][i] = static_cast<float>(u);
      V[j][i] = static_cast<float>(v);
    }
  }
  static constexpr float kTap[5][2] = {{1.053f, 0.491f}, {-1.053f, -0.491f}, {-0.491f, 1.053f}, {0.491f, -1.053f}, {0.f, 0.f}};
  const int W = c.width;
  const uint8_t* const img = images + static_cast<size_t>(cam) * c.height * W * ch;
  const uint8_t* const keep = keep_[cam].data();
  const size_t row = static_cast<size_t>(W) * ch;
  const int first = taps == 4 ? 0 : 4;
  const float mean = taps == 4 ? 1.f / 12.f : 1.f / 3.f;
  for (int y = 0; y < ny; ++y) {
    const int j = std::min(y / kStep, my - 2);
    const float fy = static_cast<float>(y - j * kStep) / kStep;
    for (int x = 0; x < nx; ++x) {
      const int i = std::min(x / kStep, mx - 2);
      const float fx = static_cast<float>(x - i * kStep) / kStep;
      const float a = U[j][i] + fx * (U[j][i + 1] - U[j][i]), b = U[j + 1][i] + fx * (U[j + 1][i + 1] - U[j + 1][i]), u = a + fy * (b - a);
      const float e = V[j][i] + fx * (V[j][i + 1] - V[j][i]), f = V[j + 1][i] + fx * (V[j + 1][i + 1] - V[j + 1][i]), v = e + fy * (f - e);
      if (!keep[static_cast<size_t>(static_cast<int>(v + 0.5f)) * W + static_cast<int>(u + 0.5f)]) return false;
      float s = 0;
      for (int t = first; t < first + taps; ++t) {
        const float tu = u + kTap[t][0], tv = v + kTap[t][1];
        const int iu = static_cast<int>(tu), iv = static_cast<int>(tv);
        const float gu = tu - iu, gv = tv - iv;
        const uint8_t *p = img + iv * row + static_cast<size_t>(iu) * ch, *q = p + row;
        const float p0 = static_cast<float>(p[0] + p[1] + p[2]), p1 = static_cast<float>(p[ch] + p[ch + 1] + p[ch + 2]);
        const float q0 = static_cast<float>(q[0] + q[1] + q[2]), q1 = static_cast<float>(q[ch] + q[ch + 1] + q[ch + 2]);
        const float top = p0 + gu * (p1 - p0), low = q0 + gu * (q1 - q0);
        s += top + gv * (low - top);
      }
      out[y * nx + x] = s * mean;
    }
  }
  return true;
}

// Does the left camera of the pair measure a distance at this place of the grid that the network trusts, without an edge close by? range [m] from the camera.
bool CalibrationWatch::Trusted(int pair, int x, int y, const float* q, const uint8_t* state, const float* trust, float* range) const {
  const direct_map::PairFrame& F = frames_[pair];
  const double phi = (x - (kW - 1) / 2.0) / kPxC, al = ((kH - 1) / 2.0 - y) / kPxR;
  double d[3];
  for (int k = 0; k < 3; ++k) d[k] = std::cos(phi) * (std::cos(al) * F.e[1][k] + std::sin(al) * F.e[2][k]) + std::sin(phi) * F.e[0][k];
  const int k = F.cam[0];
  constexpr double pxr = f7::kPxd * kDeg;                                      // (WindowRay, backwards)
  const double az = std::remainder(std::atan2(d[1], d[0]) - rig_.cam[k].azimuth, 2 * f7::kPi), el = std::asin(std::min(1.0, std::max(-1.0, d[2])));
  const int col = static_cast<int>(std::lround((f7::kWinW - 1) / 2.0 - az * pxr)), row = static_cast<int>(std::lround((f7::kWinH - 1) / 2.0 - (el - f7::kElC) * pxr));
  constexpr int R = 2;
  if (row < R || col < R || row >= f7::kWinH - R || col >= f7::kWinW - R) return false;
  const size_t at = (static_cast<size_t>(k) * f7::kWinH + row) * f7::kWinW + col;
  const float q0 = q[at];
  if (!(q0 >= f7::kK / 40.0 && q0 <= f7::kK / 0.3)) return false;
  for (const int o : {0, -R, R, -R * f7::kWinW, R * f7::kWinW}) {
    const size_t i = at + static_cast<std::ptrdiff_t>(o);
    if (state[i] != 1 || !(trust[i] >= opt_.trust_min) || !(std::fabs(q[i] - q0) <= 0.1f * q0)) return false;
  }
  *range = static_cast<float>(f7::kK) / q0;
  return true;
}

// Texture in every direction (a corner): the smaller eigenvalue of the mean gradient matrix of a left patch
bool CalibrationWatch::Textured(const float* patch) const {
  double xx = 0, yy = 0, xy = 0;
  for (int j = 1; j < kLeft - 1; ++j)
    for (int i = 1; i < kLeft - 1; ++i) {
      const float* m = patch + j * kLeft + i;
      const double gx = 0.5 * (m[1] - m[-1]), gy = 0.5 * (m[kLeft] - m[-kLeft]);
      xx += gx * gx; yy += gy * gy; xy += gx * gy;
    }
  constexpr double n = (2 * kHalf + 1) * (2 * kHalf + 1);
  return !((xx + yy) / 2 - std::sqrt((xx - yy) * (xx - yy) / 4 + xy * xy) < n * opt_.texture_min);
}

// The patch around P->x, y in the picture of the camera with P->role, and the one in the other camera's picture around the place where the distance `range` puts it
bool CalibrationWatch::CutBoth(Place* P, float range, const uint8_t* images, int channels) const {
  const direct_map::PairFrame& F = frames_[P->pair];
  const double phi = (P->x - (kW - 1) / 2.0) / kPxC, al = ((kH - 1) / 2.0 - P->y) / kPxR;
  const CameraCalib &a = rig_.cam[F.cam[P->role]], &b = rig_.cam[F.cam[1 - P->role]];
  double X[3], u[3] = {0, 0, 0};
  for (int k = 0; k < 3; ++k) X[k] = a.C[k] - b.C[k] + range * (std::cos(phi) * (std::cos(al) * F.e[1][k] + std::sin(al) * F.e[2][k]) + std::sin(phi) * F.e[0][k]);
  for (int e = 0; e < 3; ++e)
    for (int k = 0; k < 3; ++k) u[e] += F.e[e][k] * X[k];
  const double xr = std::atan2(u[0], std::hypot(u[1], u[2])) * kPxC + (kW - 1) / 2.0;
  if (!(xr > 0 && xr < kW)) return false;
  P->xr = static_cast<int>(std::lround(xr));
  const int nx = Wide(P->side), ny = High();
  return Cut(P->pair, 1 - P->role, P->xr - nx / 2, P->y - ny / 2, nx, ny, images, channels, 4, P->right) &&
         Cut(P->pair, P->role, P->x - kLeft / 2, P->y - kLeft / 2, kLeft, kLeft, images, channels, 4, P->left);
}

// The place (x, y) of camera k in the pair in which it is the left one: where is it in the pair in which it is the right one, and is there room for the comparison?
bool CalibrationWatch::SeenByBoth(int k, int x, int y, int* x2, int* y2) const {
  const direct_map::PairFrame &A = frames_[as_left_[k]], &B = frames_[as_right_[k]];
  const double phi = (x - (kW - 1) / 2.0) / kPxC, al = ((kH - 1) / 2.0 - y) / kPxR;
  double u[3] = {0, 0, 0};
  for (int j = 0; j < 3; ++j) {
    const double d = std::cos(phi) * (std::cos(al) * A.e[1][j] + std::sin(al) * A.e[2][j]) + std::sin(phi) * A.e[0][j];
    for (int e = 0; e < 3; ++e) u[e] += B.e[e][j] * d;
  }
  *x2 = static_cast<int>(std::lround(std::atan2(u[0], std::hypot(u[1], u[2])) * kPxC + (kW - 1) / 2.0));
  *y2 = static_cast<int>(std::lround((kH - 1) / 2.0 - std::atan2(u[2], u[1]) * kPxR));
  const int h = High() / 2;
  return x >= kLeft && x < kW - kLeft && y >= h && y < kH - h && *x2 >= kLeft && *x2 < kW - kLeft && *y2 >= h && *y2 < kH - h;
}

void CalibrationWatch::Take(const uint8_t* images, int channels, const float* q, const uint8_t* state, const float* trust, double time) {
  if (time < time_) Clear();                                                   // the clock was set back: what is stored has no age any more
  time_ = time;
  while (!matches_.empty() && matches_.front().time <= time - opt_.window_s) matches_.pop_front();
  while (!shared_.empty() && shared_.front().time <= time - opt_.window_s) shared_.pop_front();
  counts_ = Counts();
  n_places_ = n_places3_ = 0;
  const int want = opt_.places / 4, want3 = opt_.shared_places / 4;
  if (places_.size() < static_cast<size_t>(4) * want) places_.resize(static_cast<size_t>(4) * want);
  if (places3_.size() < static_cast<size_t>(8) * want3) places3_.resize(static_cast<size_t>(8) * want3);
  constexpr int NX = 8, NY = 5;                                                // the places are spread over the window: one from each of 40 parts in turn, in random order
  std::array<int, NX * NY> part;
  for (int p = 0; p < 4; ++p) {
    std::iota(part.begin(), part.end(), 0);
    for (int i = NX * NY - 1; i > 0; --i) std::swap(part[i], part[Random(&random_) % (i + 1)]);
    for (int t = 0, got = 0; t < want * opt_.tries && got < want; ++t) {
      const int c = part[t % (NX * NY)], w = kW / NX, h = kH / NY;
      const int x = (c % NX) * w + static_cast<int>(Random(&random_) % w), y = (c / NX) * h + static_cast<int>(Random(&random_) % h);
      ++counts_.tried;
      float range = 0;
      if (!Trusted(p, x, y, q, state, trust, &range)) continue;
      ++counts_.trusted;
      Place& P = places_[n_places_];
      if (!Cut(p, 0, x - kLeft / 2, y - kLeft / 2, kLeft, kLeft, images, channels, 1, P.left) || !Textured(P.left)) continue;
      ++counts_.textured;
      P.pair = p; P.role = 0; P.x = x; P.y = y; P.side = kSide;
      if (!CutBoth(&P, range, images, channels)) continue;
      ++n_places_;
      ++got;
    }
  }
  // places near the axis of every camera, for both of its pairs
  for (int k = 0; k < 4; ++k) {
    const int width = strip_[k][1] - strip_[k][0] + 1;
    if (width <= 0) continue;
    for (int t = 0, got = 0; t < want3 * opt_.tries && got < want3; ++t) {
      const int x = strip_[k][0] + static_cast<int>(Random(&random3_) % width), y = static_cast<int>(Random(&random3_) % kH);
      Place *A = &places3_[n_places3_], *B = A + 1;
      float range = 0;
      if (!SeenByBoth(k, x, y, &B->x, &B->y) || !Trusted(as_left_[k], x, y, q, state, trust, &range)) continue;
      if (!Cut(as_left_[k], 0, x - kLeft / 2, y - kLeft / 2, kLeft, kLeft, images, channels, 1, A->left) || !Textured(A->left)) continue;
      A->pair = as_left_[k]; A->role = 0; A->x = x; A->y = y;
      B->pair = as_right_[k]; B->role = 1;
      A->side = B->side = kSideShared;                                         // (a camera that is turned puts the place far from where the merged distance puts it)
      if (!CutBoth(A, range, images, channels) || !CutBoth(B, range, images, channels)) continue;
      n_places3_ += 2;
      ++got;
    }
  }
}

int CalibrationWatch::Compare() {
  int n = 0;
  Match m;
  m.time = time_;
  for (size_t i = 0; i < n_places_; ++i) {
    if (!Compare(places_[i], &m)) continue;
    matches_.push_back(m);
    ++n;
  }
  for (size_t i = 0; i < n_places3_; i += 2) {
    Shared s;
    s.time = s.a.time = s.b.time = time_;
    if (!Compare(places3_[i], &s.a) || !Compare(places3_[i + 1], &s.b)) continue;
    shared_.push_back(s);
    ++counts_.shared;
  }
  n_places_ = n_places3_ = 0;
  counts_.matched = n;
  return n;
}

// The place of the left patch in the right one: the best of the whole-pixel positions, then steps of least squares over place, contrast and brightness
bool CalibrationWatch::Compare(const Place& P, Match* m) const {
  constexpr int N = 2 * kHalf + 1, NN = N * N;
  const int nx = Wide(P.side), ny = High(), cx = nx / 2, cy = ny / 2;
  float T[NN], mean = 0, size = 0;
  for (int j = 0; j < N; ++j)
    for (int i = 0; i < N; ++i) mean += T[j * N + i] = P.left[(j + 1) * kLeft + i + 1];
  mean /= NN;
  float Z[NN];
  for (int i = 0; i < NN; ++i) { Z[i] = T[i] - mean; size += Z[i] * Z[i]; }
  if (!(size > NN)) return false;
  auto alike = [&](const float* I, int stride) {                               // correlation of a patch with the left one, -1 .. 1
    float s = 0, ss = 0, st = 0;
    for (int j = 0; j < N; ++j) {
      const float *r = I + j * stride, *z = Z + j * N;
      for (int i = 0; i < N; ++i) { s += r[i]; ss += r[i] * r[i]; st += r[i] * z[i]; }
    }
    const float v = ss - s * s / NN;
    return v > 1e-3f * NN ? st / std::sqrt(v * size) : -1.f;
  };
  float best = -2, px = 0, py = 0;
  for (int dy = -opt_.rows; dy <= opt_.rows; ++dy)
    for (int dx = -P.side; dx <= P.side; ++dx) {
      const float c = alike(P.right + (cy + dy - kHalf) * nx + cx + dx - kHalf, nx);
      if (c > best) { best = c; px = static_cast<float>(dx); py = static_cast<float>(dy); }
    }
  if (best < 0.6f) return false;
  constexpr int M = N + 2;                                                     // with a border for the gradients
  float I[M * M];
  auto sample = [&] {
    const int x = static_cast<int>(std::floor(px)), y = static_cast<int>(std::floor(py));
    const float fx = px - x, fy = py - y, a = (1 - fx) * (1 - fy), b = fx * (1 - fy), c = (1 - fx) * fy, d = fx * fy;
    for (int j = 0; j < M; ++j) {
      const float *r = P.right + (cy + y - kHalf - 1 + j) * nx + cx + x - kHalf - 1, *s = r + nx;
      for (int i = 0; i < M; ++i) I[j * M + i] = a * r[i] + b * r[i + 1] + c * s[i] + d * s[i + 1];
    }
  };
  double step = 1;
  for (int it = 0; it < 8 && step > 0.004; ++it) {
    sample();
    double A[16] = {0}, b[4] = {0};
    for (int j = 0; j < N; ++j)
      for (int i = 0; i < N; ++i) {
        const float* c = I + (j + 1) * M + i + 1;
        const double g[4] = {0.5 * (c[1] - c[-1]), 0.5 * (c[M] - c[-M]), c[0], 1.0}, r = T[j * N + i] - c[0];
        for (int k = 0; k < 4; ++k) {
          b[k] += g[k] * r;
          for (int l = 0; l <= k; ++l) A[k * 4 + l] += g[k] * g[l];
        }
      }
    for (int k = 0; k < 4; ++k) A[k * 5] += 1e-2;
    if (!Solve(A, b, 4)) return false;
    px += static_cast<float>(std::min(1.0, std::max(-1.0, b[0])));
    py += static_cast<float>(std::min(1.0, std::max(-1.0, b[1])));
    step = std::max(std::fabs(b[0]), std::fabs(b[1]));
    if (!(std::fabs(px) < P.side + 0.99f && std::fabs(py) < opt_.rows + 0.99f)) return false;      // (as far as the right patch reaches; false for "not a number" as well)
  }
  if (step > 0.05) return false;
  sample();
  if (alike(I + M + 1, M) < 0.9f) return false;
  m->pair = P.pair;
  m->phi_l = static_cast<float>((P.x - (kW - 1) / 2.0) / kPxC);
  m->al_l = static_cast<float>(((kH - 1) / 2.0 - P.y) / kPxR);
  m->phi_r = static_cast<float>((P.xr + px - (kW - 1) / 2.0) / kPxC);
  m->al_r = static_cast<float>(((kH - 1) / 2.0 - (P.y + py)) / kPxR);
  if (P.role == 1) { std::swap(m->phi_l, m->phi_r); std::swap(m->al_l, m->al_r); }
  return true;
}

// false: too few matches
bool CalibrationWatch::FitTurns(const std::deque<Match>& matches, const RowMap* map, Fit* out, std::vector<Row>* used) const {
  std::array<std::vector<Row>, 4> pairs;
  for (const Match& m : matches) {
    Row r;
    r.e = static_cast<double>(m.al_r) - m.al_l;
    if (map) {
      int at[4];
      double w[4], support = 0;
      Nodes(m.phi_l, m.al_l, at, w);
      for (int i = 0; i < 4; ++i) {
        r.e -= w[i] * map->deg[m.pair][at[i]] / kDeg;
        support += w[i] * map->support[m.pair][at[i]];
      }
      if (support < kMapSupport) continue;
    }
    const direct_map::PairFrame& F = frames_[m.pair];
    double a[3], b[3];
    RowJacobian(F, m.phi_l, m.al_l, a);
    RowJacobian(F, m.phi_r, m.al_r, b);
    for (int j = 0; j < 3; ++j) { r.J[3 * F.cam[1] + j] += b[j]; r.J[3 * F.cam[0] + j] -= a[j]; }
    BaselineJacobian(F, m.al_l, a);
    BaselineJacobian(F, m.al_r, b);
    for (int j = 0; j < 3; ++j) { r.D[3 * F.cam[0] + j] += a[j]; r.D[3 * F.cam[1] + j] -= b[j]; }
    pairs[m.pair].push_back(r);
    ++out->matches;
  }
  if (out->matches < std::max(opt_.min_matches, 30)) return false;
  // Every pair by itself first: its matches have to agree on one turn of its right camera, whatever the size. Those that do not are wrong ones; when it is too many of them (a hand
  // in front of a camera, a pattern that repeats itself) the pair is left out
  std::vector<Row>& rows = *used;
  rows.clear();
  for (int p = 0; p < 4; ++p) {
    out->agree[p] = 0;
    if (pairs[p].size() < static_cast<size_t>(kFewest)) continue;
    double x[3];
    std::vector<double> left;
    const double reach = std::max(4 * RobustFit(pairs[p], 3 * frames_[p].cam[1], 3, {kOne / 9, 0, 0, 0, kOne / 9, 0, 0, 0, kOne / 9}, x, &left), 0.2 / kDeg);
    const auto good = std::count_if(left.begin(), left.end(), [&](double r) { return std::fabs(r) < reach; });
    if (reach > 1.0 / kDeg || good < kFewest || 5 * good < 3 * static_cast<std::ptrdiff_t>(left.size())) continue;
    out->agree[p] = static_cast<int>(good);
    for (size_t i = 0; i < left.size(); ++i)
      if (std::fabs(left[i]) < reach) rows.push_back(pairs[p][i]);
  }
  // One pair alone is no verdict: when the topics of two neighbouring cameras are exchanged, only one is left whose cameras see the same things
  if (std::count(out->agree.begin(), out->agree.end(), 0) > 2) return false;
  if (static_cast<int>(rows.size()) < std::max(2 * opt_.min_matches / 5, 30)) return false;
  std::vector<double> size;
  for (const Row& r : rows) size.push_back(r.e);
  out->rows_deg = MedianSize(size) * kDeg;
  RobustFit(rows, 0, 12, TurnsPrior(), out->turns.data());
  double sum = 0;
  for (const Row& r : rows) {
    double f = 0;
    for (int k = 0; k < 12; ++k) f += r.J[k] * out->turns[k];
    sum += f * f;
  }
  out->shift_deg = std::sqrt(sum / rows.size()) * kDeg;
  // which camera? The turn of one camera alone against the row differences (the wrong matches are out: plain least squares)
  double before = 1e-12;
  for (const Row& r : rows) before += r.e * r.e;
  for (int k = 0; k < 4; ++k) {
    double x[3], rest = 0;
    std::vector<double> left;
    RobustFit(rows, 3 * k, 3, {kOne, 0, 0, 0, kOne, 0, 0, 0, kOne}, x, &left, 1);
    for (const double r : left) rest += r * r;
    out->Name(k, 1 - rest / before, std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) * kDeg);
  }
  return true;
}

// The turns that explain the rows (those that FitTurns() has used) and the places seen by three cameras together. false: too few of these places, or a pair says nothing (with a
// covered camera only the places near the opposite one are left: too little to tell the turns apart)
bool CalibrationWatch::FitBoth(const std::vector<Row>& rows, const std::deque<Shared>& shared, const std::array<int, 4>& agree, Fit* out) const {
  if (std::count(agree.begin(), agree.end(), 0) > 0) return false;
  std::vector<Row> places;
  double base = 0;
  for (const auto& F : frames_) base += F.b / 4;
  for (const Shared& s : shared) {
    const direct_map::PairFrame &A = frames_[s.a.pair], &B = frames_[s.b.pair];
    // 1 / distance from the camera that both pairs have, once as the left and once as the right camera
    const double la = s.a.phi_l, ra = s.a.phi_r, lb = s.b.phi_l, rb = s.b.phi_r, ga = base / A.b, gb = base / B.b;
    Row r;
    r.e = gb * (std::cos(rb) * std::tan(lb) - std::sin(rb)) - ga * (std::sin(la) - std::cos(la) * std::tan(ra));
    auto add = [&](const direct_map::PairFrame& F, int role, double al, double by) {
      double J[3];
      BaselineJacobian(F, al, J);
      for (int j = 0; j < 3; ++j) r.J[3 * F.cam[role] + j] += by * J[j];
    };
    add(B, 0, s.b.al_l, gb * std::cos(rb) / (std::cos(lb) * std::cos(lb)));
    add(B, 1, s.b.al_r, -gb * (std::sin(rb) * std::tan(lb) + std::cos(rb)));
    add(A, 0, s.a.al_l, -ga * (std::cos(la) + std::sin(la) * std::tan(ra)));
    add(A, 1, s.a.al_r, ga * std::cos(la) / (std::cos(ra) * std::cos(ra)));
    places.push_back(r);
  }
  out->matches = static_cast<int>(places.size());
  if (out->matches < std::max(opt_.min_shared, 20)) return false;
  std::array<double, 2> scatter{};
  RobustFit<Row>({&rows, &places}, {0.02 / kDeg, 0.08 / kDeg}, TurnsPrior(), out->turns.data(), &scatter);
  double sum = 0;
  for (const Row& r : rows) {
    double f = 0;
    for (int k = 0; k < 12; ++k) f += r.D[k] * out->turns[k];
    sum += f * f;
  }
  out->shift_deg = std::sqrt(sum / rows.size()) * kDeg;
  // which camera? As in FitTurns(), with both kinds in units of their scatter and without those that the common fit leaves far off
  std::vector<Row> all;
  double before = 1e-12;
  for (int k = 0; k < 2; ++k)
    for (Row r : k ? places : rows) {
      double rest = r.e;
      for (int j = 0; j < 12; ++j) rest += r.J[j] * out->turns[j];
      if (std::fabs(rest) > 2.5 * scatter[k]) continue;
      r.e /= scatter[k];
      for (double& j : r.J) j /= scatter[k];
      before += r.e * r.e;
      all.push_back(r);
    }
  for (int k = 0; k < 4; ++k) {
    double x[3], rest = 0;
    std::vector<double> left;
    RobustFit(all, 3 * k, 3, {kOne, 0, 0, 0, kOne, 0, 0, 0, kOne}, x, &left, 1);
    for (const double r : left) rest += r * r;
    out->Name(k, 1 - rest / before, std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) * kDeg);
  }
  return true;
}

// The camera whose turn alone explains most, and the share of the next best
void CalibrationWatch::Fit::Name(int k, double part, double turn) {
  if (camera >= 0 && part <= share) {
    next = std::max(next, part);
    return;
  }
  next = camera < 0 ? 0 : share;
  camera = k;
  share = part;
  turn_deg = turn;
}

CalibrationWatch::Verdict CalibrationWatch::Judge(const std::deque<Match>& matches, const std::deque<Shared>& shared) const {
  Verdict v;
  v.matches = static_cast<int>(matches.size());
  v.shared = static_cast<int>(shared.size());
  double last = -std::numeric_limits<double>::infinity();
  for (const Match& m : matches) {
    ++v.per_pair[m.pair];
    if (m.time != last) { ++v.sets; last = m.time; }
  }
  std::vector<Row> used, used_map;
  if (v.sets < opt_.min_sets || !FitTurns(matches, nullptr, &v.plain, &used)) return v;
  v.judged = true;
  v.with_map = has_map() && FitTurns(matches, &map_, &v.map, &used_map);
  v.with_shared = FitBoth(used, shared, v.plain.agree, &v.both);
  const double fewer = std::count(v.plain.agree.begin(), v.plain.agree.end(), 0) > 0 ? 1.2 : 1.0;      // (a covered camera takes two pairs away)
  v.limit_deg = fewer * opt_.limit_deg;
  v.map_limit_deg = fewer * opt_.map_limit_deg;
  v.yaw_limit_deg = opt_.yaw_limit_deg;
  const bool rows = v.plain.shift_deg >= v.limit_deg || (v.with_map && v.map.shift_deg >= v.map_limit_deg), distances = v.with_shared && v.both.shift_deg >= v.yaw_limit_deg;
  v.alarm = rows || distances;
  v.by_rows = rows || !distances;
  return v;
}

CalibrationWatch::Says CalibrationWatch::Settle(const Verdict& v, double time) {
  if (!v.judged) return says_;
  if (same_ == 0 || v.alarm != same_alarm_ || time < same_since_) {
    same_ = 0;
    same_alarm_ = v.alarm;
    same_since_ = time;
  }
  if (++same_ >= opt_.min_sets && time - same_since_ >= opt_.hold_s) says_ = v.alarm ? Says::kDoesNotFit : Says::kFits;
  return says_;
}

std::string CalibrationWatch::UseMap(const RowMap& map) {
  if (map.rig != RigSum(rig_)) return "it was made with another calibration (checksum " + map.rig + ", this one has " + RigSum(rig_) + ")";
  map_ = map;
  return "";
}

RowMap CalibrationWatch::MakeMap(const std::vector<Match>& matches) const {
  constexpr int N = RowMap::kN, K = RowMap::kNodes;
  // the map is smooth: a change of its slope costs as much as 30 matches that are off by the same amount
  std::vector<double> smooth(static_cast<size_t>(K) * K, 0.0);
  auto line = [&](int a, int b, int c) {
    const int i[3] = {a, b, c};
    const double g[3] = {1, -2, 1};
    for (int p = 0; p < 3; ++p)
      for (int q = 0; q < 3; ++q) smooth[i[p] * K + i[q]] += 30.0 * g[p] * g[q];
  };
  for (int y = 0; y < N; ++y)
    for (int x = 0; x < N; ++x) {
      if (x > 0 && x < N - 1) line(y * N + x - 1, y * N + x, y * N + x + 1);
      if (y > 0 && y < N - 1) line((y - 1) * N + x, y * N + x, (y + 1) * N + x);
    }
  for (int i = 0; i < K; ++i) smooth[i * K + i] += 1e-3;
  RowMap map;
  map.rig = RigSum(rig_);
  map.matches = static_cast<int>(matches.size());
  double last = -std::numeric_limits<double>::infinity();
  for (const Match& m : matches)
    if (m.time != last) { ++map.sets; last = m.time; }
  for (int p = 0; p < 4; ++p) {
    struct At { int at[4]; double w[4], e; };
    std::vector<At> rows;
    for (const Match& m : matches) {
      if (m.pair != p) continue;
      At a;
      Nodes(m.phi_l, m.al_l, a.at, a.w);
      a.e = static_cast<double>(m.al_r) - m.al_l;
      rows.push_back(a);
    }
    if (rows.size() < 50) continue;                                            // (no support: these places will not be judged)
    std::vector<double> x(K, 0.0), r(rows.size()), A, b;
    for (int it = 0; it < 8; ++it) {
      for (size_t i = 0; i < rows.size(); ++i) {
        r[i] = rows[i].e;
        for (int k = 0; k < 4; ++k) r[i] -= rows[i].w[k] * x[rows[i].at[k]];
      }
      const double reach = 3 * std::max(1.4826 * MedianSize(r), 1e-5);
      A = smooth;
      b.assign(K, 0.0);
      map.support[p].fill(0.0);
      for (size_t i = 0; i < rows.size(); ++i) {
        const double u = r[i] / reach, w = it == 0 ? (std::fabs(r[i]) < 1.5 / kDeg ? 1.0 : 0.0) : (std::fabs(u) < 1 ? (1 - u * u) * (1 - u * u) : 0.0);
        for (int k = 0; k < 4; ++k) {
          const double wk = w * rows[i].w[k];
          b[rows[i].at[k]] += wk * rows[i].e;
          map.support[p][rows[i].at[k]] += wk;
          for (int l = 0; l < 4; ++l) A[rows[i].at[k] * K + rows[i].at[l]] += wk * rows[i].w[l];
        }
      }
      if (!Solve(A.data(), b.data(), K)) break;
      x = b;
    }
    for (int i = 0; i < K; ++i) map.deg[p][i] = x[i] * kDeg;
  }
  return map;
}

std::string CalibrationWatch::RigSum(const RigCalib& rig) {
  uint64_t h = 1469598103934665603ull;                                         // FNV-1a over the numbers as text
  auto add = [&](double v) {
    char s[32];
    const int n = std::snprintf(s, sizeof s, "%.9g ", v == 0 ? 0.0 : v);
    for (int i = 0; i < n; ++i) h = (h ^ static_cast<uint8_t>(s[i])) * 1099511628211ull;
  };
  for (const CameraCalib& c : rig.cam) {
    for (const double v : {c.fx, c.fy, c.cx, c.cy, c.k[0], c.k[1], c.k[2], c.k[3], c.p1, c.p2, c.s, static_cast<double>(c.width), static_cast<double>(c.height)}) add(v);
    for (const auto& r : c.R) for (const double v : r) add(v);
    for (const double v : c.C) add(v);
  }
  char s[17];
  std::snprintf(s, sizeof s, "%016llx", static_cast<unsigned long long>(h));
  return s;
}

}  // namespace depth_estimation
