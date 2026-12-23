#include "depth_estimation_ros2/rig_calibration.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace depth_estimation {
namespace {

struct Rigid {
  double R[3][3];
  double t[3];
};

Rigid Identity() {
  Rigid T{};
  for (int i = 0; i < 3; ++i) T.R[i][i] = 1.0;
  return T;
}

Rigid Mul(const Rigid& A, const Rigid& B) {  // A * B
  Rigid T{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) T.R[i][j] += A.R[i][k] * B.R[k][j];
    T.t[i] = A.t[i];
    for (int k = 0; k < 3; ++k) T.t[i] += A.R[i][k] * B.t[k];
  }
  return T;
}

Rigid Inv(const Rigid& A) {
  Rigid T{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) T.R[i][j] = A.R[j][i];
  }
  for (int i = 0; i < 3; ++i) {
    T.t[i] = 0;
    for (int k = 0; k < 3; ++k) T.t[i] -= T.R[i][k] * A.t[k];
  }
  return T;
}

Rigid FromRowMajor(const std::vector<double>& m, const std::string& what) {
  if (m.size() != 16) throw std::runtime_error(what + ": expected 16 values (4x4, row-major)");
  Rigid T{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) T.R[i][j] = m[4 * i + j];
    T.t[i] = m[4 * i + 3];
  }
  return T;
}

Rigid FromYaml(const YAML::Node& n, const std::string& what) {
  std::vector<double> m;
  if (!n.IsSequence()) throw std::runtime_error(what + ": not a matrix");
  for (const auto& row : n) {
    if (row.IsSequence()) {
      for (const auto& v : row) m.push_back(v.as<double>());
    } else {
      m.push_back(row.as<double>());
    }
  }
  return FromRowMajor(m, what);
}

double Kb(double th, const double k[4]) {
  const double t2 = th * th;
  return th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
}

// Largest usable angle from the axis: where the image radius reaches theta_max - 4 px (the fleet's lens-circle mask), or where
// the calibrated polynomial stops increasing, whichever comes first.
double LensLimit(const CameraCalib& c, double theta_max, double fallback) {
  double th = 0, prev = 0;
  if (theta_max > 0) {
    const double target = theta_max - 4.0 / (0.5 * (c.fx + c.fy));
    while (th < 2.3) {
      th += 5e-4;
      const double v = Kb(th, c.k);
      if (v <= prev) return th - 5e-4;
      if (v >= target) return th;
      prev = v;
    }
    return 2.3;
  }
  while (th < fallback) {
    th += 5e-4;
    const double v = Kb(th, c.k);
    if (v <= prev) return th - 5e-4;
    prev = v;
  }
  return fallback;
}

// "p1,p2,s;p1,p2,s;p1,p2,s;p1,p2,s", alone in the file or as the value of an OV_NONRADIAL='...' line among other KEY=VALUE lines
// (the flight_stiffness.env of a deployed VIO calibration). Returns false when the file has an empty OV_NONRADIAL (no terms).
bool ReadLensTerms(const std::string& path, std::vector<std::array<double, 3>>* out) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open lens terms file " + path);
  std::string line, value, all;
  bool keyed = false;
  while (std::getline(f, line)) {
    const auto k = line.find("OV_NONRADIAL=");
    if (k != std::string::npos) {
      if (line.find('#') > k) value = line.substr(k + 13);  // the last such line wins, as for a sourcing shell; one that is commented out does not count
      keyed = true;
    }
    all += line + "\n";
  }
  if (!keyed) value = all;
  std::string clean;
  for (char ch : value)
    if (ch != '\'' && ch != '"' && ch != ' ' && ch != '\n' && ch != '\r' && ch != '\t') clean += ch;
  if (clean.empty()) return false;
  std::stringstream cams(clean);
  std::string cam;
  while (std::getline(cams, cam, ';')) {
    std::stringstream vals(cam);
    std::string v;
    std::array<double, 3> q{0, 0, 0};
    int i = 0;
    try {
      while (std::getline(vals, v, ',') && i < 3) q[i++] = std::stod(v);
    } catch (const std::exception&) {
      throw std::runtime_error("lens terms file " + path + ": cannot read the numbers");
    }
    if (i == 3) out->push_back(q);
  }
  if (out->size() != 4) throw std::runtime_error("lens terms file " + path + ": expected 4 cameras x 3 values (p1,p2,s;...)");
  return true;
}

}  // namespace

RigCalib LoadRigCalibration(const std::string& yaml_path, const CalibOptions& opt) {
  std::ifstream f(yaml_path);
  if (!f) throw std::runtime_error("cannot open calibration file " + yaml_path);
  std::stringstream ss;
  std::string line;
  bool first = true;
  while (std::getline(f, line)) {
    if (first && line.rfind("%YAML", 0) == 0) {  // OpenCV-style header, not valid for yaml-cpp
      first = false;
      continue;
    }
    first = false;
    ss << line << "\n";
  }
  const YAML::Node root = YAML::Load(ss.str());
  RigCalib rig;
  rig.source = yaml_path;
  const Rigid body_from_calib = opt.body_from_calib.empty() ? Identity() : FromRowMajor(opt.body_from_calib, "body_from_calib");
  Rigid calib_from_prev = Identity();  // for T_cn_cnm1 chains: calib frame = cam0
  for (int k = 0; k < 4; ++k) {
    const std::string name = "cam" + std::to_string(k);
    const YAML::Node n = root[name];
    if (!n) throw std::runtime_error(yaml_path + ": missing " + name);
    CameraCalib& c = rig.cam[k];
    const auto model = n["distortion_model"] ? n["distortion_model"].as<std::string>() : std::string("equidistant");
    if (model != "equidistant") throw std::runtime_error(name + ": distortion_model must be equidistant, got " + model);
    const auto in = n["intrinsics"].as<std::vector<double>>();
    const auto di = n["distortion_coeffs"].as<std::vector<double>>();
    if (in.size() != 4 || di.size() != 4) throw std::runtime_error(name + ": need 4 intrinsics and 4 distortion_coeffs");
    c.fx = in[0]; c.fy = in[1]; c.cx = in[2]; c.cy = in[3];
    for (int i = 0; i < 4; ++i) c.k[i] = di[i];
    const auto res = n["resolution"].as<std::vector<int>>();
    c.width = res.at(0); c.height = res.at(1);
    // a calibration with such numbers would give points at wrong places, or half of the points, without a message
    if (!(c.fx > 0 && c.fy > 0) || !std::isfinite(c.fx + c.fy + c.cx + c.cy)) throw std::runtime_error(yaml_path + ": " + name + ": intrinsics [fx, fy, cx, cy] must be finite, the focal lengths positive");
    if (!std::isfinite(di[0] + di[1] + di[2] + di[3])) throw std::runtime_error(yaml_path + ": " + name + ": distortion_coeffs must be finite");
    if (c.width <= 0 || c.height <= 0) throw std::runtime_error(yaml_path + ": " + name + ": resolution must be positive");
    Rigid calib_from_cam;
    if (n["T_imu_cam"]) {
      calib_from_cam = FromYaml(n["T_imu_cam"], name + ".T_imu_cam");
    } else if (n["T_cam_imu"]) {
      calib_from_cam = Inv(FromYaml(n["T_cam_imu"], name + ".T_cam_imu"));
    } else {
      if (k > 0) {
        if (!n["T_cn_cnm1"]) throw std::runtime_error(name + ": need T_imu_cam, T_cam_imu or T_cn_cnm1");
        calib_from_prev = Mul(calib_from_prev, Inv(FromYaml(n["T_cn_cnm1"], name + ".T_cn_cnm1")));
      }
      calib_from_cam = calib_from_prev;
      if (opt.body_from_calib.empty())
        throw std::runtime_error(yaml_path + ": a camera-only chain (T_cn_cnm1) needs body_from_calib = pose of cam0 in the body frame");
    }
    const Rigid T = Mul(body_from_calib, calib_from_cam);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) c.R[i][j] = T.R[i][j];
      c.C[i] = T.t[i];
      if (!std::isfinite(T.R[i][0] + T.R[i][1] + T.R[i][2] + T.t[i])) throw std::runtime_error(yaml_path + ": " + name + ": the pose must be finite");
    }
    c.azimuth = std::atan2(c.R[1][2], c.R[0][2]);
    c.theta_limit = LensLimit(c, opt.theta_max[k], opt.fov_limit_deg * f7::kPi / 180.0);
  }
  for (int k = 0; k < 4; ++k) {                                                // the distances come from these positions: missing poses or millimetres would give any distance
    const double *p = rig.cam[k].C, *q = rig.cam[(k + 1) % 4].C, apart = std::hypot(p[0] - q[0], std::hypot(p[1] - q[1], p[2] - q[2]));
    if (apart >= 0.01 && apart <= 5) continue;
    std::ostringstream why;
    why << yaml_path << ": cam" << k << " and cam" << (k + 1) % 4 << " stand " << apart << " m apart: the poses of the cameras are missing or not in metres";
    throw std::runtime_error(why.str());
  }
  if (!opt.lens_terms_file.empty()) {
    std::vector<std::array<double, 3>> q;
    if (ReadLensTerms(opt.lens_terms_file, &q)) {
      for (int k = 0; k < 4; ++k) {
        rig.cam[k].p1 = q[k][0]; rig.cam[k].p2 = q[k][1]; rig.cam[k].s = q[k][2];
        if (!std::isfinite(q[k][0] + q[k][1] + q[k][2])) throw std::runtime_error("lens terms file " + opt.lens_terms_file + ": the numbers must be finite");
      }
    }
  }
  return rig;
}

std::string LensTermsBeside(const std::string& calibration_file) {
  const size_t slash = calibration_file.rfind('/');
  for (const char* name : {"flight_stiffness.env", "lens_terms.env"}) {
    const std::string file = (slash == std::string::npos ? "" : calibration_file.substr(0, slash + 1)) + name;
    std::ifstream f(file);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (text.empty() || (name[0] == 'f' && text.find("OV_NONRADIAL=") == std::string::npos)) continue;      // (the VIO's settings, without lens terms)
    std::vector<std::array<double, 3>> q;
    if (ReadLensTerms(file, &q)) return file;
    if (name[0] == 'f') return "";      // empty = this calibration has none (the self-calibration writes it so): a lens_terms.env beside it belongs to an older one
  }
  return "";
}

void ProjectFisheye(const CameraCalib& c, const double P[3], double* u, double* v, double* theta) {
  const double rho = std::hypot(P[0], P[1]);
  const double th = std::atan2(rho, P[2]);
  const double td = Kb(th, c.k);
  const double d = std::max(rho, 1e-12);
  const double xi = td * P[0] / d, yi = td * P[1] / d;
  double x = xi, y = yi;
  for (int it = 0; it < 10; ++it) {  // fixed point of the non-radial terms (they act on the measured coordinates)
    const double r2 = x * x + y * y;
    const double xn = xi + 2 * c.p1 * x * y + c.p2 * (r2 + 2 * x * x) + c.s * y;
    const double yn = yi + c.p1 * (r2 + 2 * y * y) + 2 * c.p2 * x * y;
    x = xn; y = yn;
  }
  *u = c.fx * x + c.cx;
  *v = c.fy * y + c.cy;
  *theta = th;
}

PieceTable BuildPieceTable(const CameraCalib& c, const uint8_t* keep) {
  const int PH = f7::kPieceH, PW = f7::kPieceW;
  const double pxr = f7::kPxdFine * 180.0 / f7::kPi;
  PieceTable t;
  t.map_x.resize(static_cast<size_t>(PH) * PW);
  t.map_y.resize(t.map_x.size());
  t.ok.resize(t.map_x.size());
  for (int i = 0; i < PH; ++i) {
    const double el = f7::kElC + ((PH - 1) / 2.0 - i) / pxr;
    const double ce = std::cos(el), se = std::sin(el);
    for (int j = 0; j < PW; ++j) {
      const double az = c.azimuth - (j - (PW - 1) / 2.0) / pxr;
      const double d[3] = {ce * std::cos(az), ce * std::sin(az), se};
      double P[3];
      for (int a = 0; a < 3; ++a) P[a] = d[0] * c.R[0][a] + d[1] * c.R[1][a] + d[2] * c.R[2][a];  // body -> camera
      double u, v, th;
      ProjectFisheye(c, P, &u, &v, &th);
      bool ok = th <= c.theta_limit && u >= 2 && u <= c.width - 3 && v >= 2 && v <= c.height - 3;
      const size_t idx = static_cast<size_t>(i) * PW + j;
      const float mx = static_cast<float>(u), my = static_cast<float>(v);
      t.map_x[idx] = mx;
      t.map_y[idx] = my;
      if (ok && keep) {  // bilinear sample of the keep mask, kept only where > 0.99
        const int x0 = static_cast<int>(std::floor(mx)), y0 = static_cast<int>(std::floor(my));
        const float ax = mx - x0, ay = my - y0;
        auto K = [&](int yy, int xx) -> float {
          return (xx >= 0 && xx < c.width && yy >= 0 && yy < c.height) ? (keep[static_cast<size_t>(yy) * c.width + xx] ? 1.f : 0.f) : 0.f;
        };
        const float val = (1 - ay) * ((1 - ax) * K(y0, x0) + ax * K(y0, x0 + 1)) + ay * ((1 - ax) * K(y0 + 1, x0) + ax * K(y0 + 1, x0 + 1));
        ok = val > 0.99f;
      }
      t.ok[idx] = ok ? 1 : 0;
    }
  }
  return t;
}

void RigArray(const RigCalib& rig, float out[16]) {
  for (int k = 0; k < 4; ++k) {
    for (int i = 0; i < 3; ++i) out[4 * k + i] = static_cast<float>(rig.cam[k].C[i]);
    out[4 * k + 3] = static_cast<float>(rig.cam[k].azimuth);
  }
}

void WindowRay(const CameraCalib& c, int row, int col, float out[3]) {
  const double pxr = f7::kPxd * 180.0 / f7::kPi;
  const double az = c.azimuth - (col - (f7::kWinW - 1) / 2.0) / pxr;
  const double el = f7::kElC + ((f7::kWinH - 1) / 2.0 - row) / pxr;
  out[0] = static_cast<float>(std::cos(el) * std::cos(az));
  out[1] = static_cast<float>(std::cos(el) * std::sin(az));
  out[2] = static_cast<float>(std::sin(el));
}

}  // namespace depth_estimation
