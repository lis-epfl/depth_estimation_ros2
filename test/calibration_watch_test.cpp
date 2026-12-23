// Test of the calibration alarm (calibration_watch.hpp) with known truth: no ROS, no GPU, no recording.
//   calibration_watch_test <calibration file> [folder for a row map]
// One line per check; the exit code is the number of checks that failed.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "depth_estimation_ros2/calibration_watch.hpp"

using namespace depth_estimation;

namespace {

constexpr double kDeg = 180.0 / f7::kPi;
constexpr size_t kWin = static_cast<size_t>(4) * f7::kWinH * f7::kWinW;
int failed = 0;

void Check(bool ok, const char* what, const std::string& numbers) {
  std::printf("%s  %s: %s\n", ok ? "PASS" : "FAIL", what, numbers.c_str());
  failed += !ok;
}

template <typename... A>
std::string Text(const char* f, A... a) {
  char s[400];
  std::snprintf(s, sizeof s, f, a...);
  return s;
}

// The rig after its cameras have been turned (rotation vectors w [deg], body frame)
RigCalib Turned(const RigCalib& rig, const double w[4][3]) {
  RigCalib r = rig;
  for (int k = 0; k < 4; ++k) {
    const double a = std::sqrt(w[k][0] * w[k][0] + w[k][1] * w[k][1] + w[k][2] * w[k][2]) / kDeg;
    if (a == 0) continue;
    const double x = w[k][0] / kDeg / a, y = w[k][1] / kDeg / a, z = w[k][2] / kDeg / a, c = std::cos(a), s = std::sin(a), t = 1 - c;
    const double M[3][3] = {{t * x * x + c, t * x * y - s * z, t * x * z + s * y}, {t * x * y + s * z, t * y * y + c, t * y * z - s * x}, {t * x * z - s * y, t * y * z + s * x, t * z * z + c}};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) r.cam[k].R[i][j] = M[i][0] * rig.cam[k].R[0][j] + M[i][1] * rig.cam[k].R[1][j] + M[i][2] * rig.cam[k].R[2][j];
  }
  return r;
}

// A room of 9 x 7 x 3.5 m around the drone; its walls carry a pattern of soft blobs
double Wall(const double C[3], const double d[3]) {                            // how far to it
  constexpr double lo[3] = {-4, -3, -1.2}, hi[3] = {5, 4, 2.3};
  double t = 1e9;
  for (int i = 0; i < 3; ++i)
    if (d[i] != 0) t = std::min(t, ((d[i] > 0 ? hi[i] : lo[i]) - C[i]) / d[i]);
  return t;
}
double Blobs(const double X[3], double size, uint32_t salt) {                  // smooth noise, 0 .. 1
  int c[3];
  double f[3], v = 0;
  for (int i = 0; i < 3; ++i) { const double x = X[i] / size + 100; c[i] = static_cast<int>(std::floor(x)); f[i] = x - c[i]; f[i] = f[i] * f[i] * (3 - 2 * f[i]); }
  for (int n = 0; n < 8; ++n) {
    uint32_t h = salt;
    double w = 1;
    for (int i = 0; i < 3; ++i) { const int b = n >> i & 1; h = (h ^ static_cast<uint32_t>(c[i] + b)) * 2654435761u; h ^= h >> 15; w *= b ? f[i] : 1 - f[i]; }
    v += w * (h % 1024) / 1023.0;
  }
  return v;
}

// The four fisheye pictures of a rig in the room, [4, height, width, channels], with noise
std::vector<uint8_t> Pictures(const RigCalib& rig, const double at[3], int ch, std::mt19937& rnd) {
  const int W = rig.cam[0].width, H = rig.cam[0].height;
  std::vector<uint8_t> img(static_cast<size_t>(4) * H * W * ch, 0);
  std::normal_distribution<double> noise(0, 1.5);
  std::vector<double> grain(4096);
  for (double& g : grain) g = noise(rnd);
  for (int k = 0; k < 4; ++k) {
    const CameraCalib& c = rig.cam[k];
    double radius[2048];                                                       // distorted angle for the angle to the axis, then backwards
    for (int i = 0; i < 2048; ++i) { const double th = i / 1000.0, t2 = th * th; radius[i] = th * (1 + t2 * (c.k[0] + t2 * (c.k[1] + t2 * (c.k[2] + t2 * c.k[3])))); }
    for (int v = 0; v < H; ++v)
      for (int u = 0; u < W; ++u) {
        // backwards through ProjectFisheye: its non-radial terms act on the measured place, then the radius table
        const double x = (u - c.cx) / c.fx, y = (v - c.cy) / c.fy, r2 = x * x + y * y;
        const double mx = x - (2 * c.p1 * x * y + c.p2 * (r2 + 2 * x * x) + c.s * y), my = y - (c.p1 * (r2 + 2 * y * y) + 2 * c.p2 * x * y);
        const double r = std::hypot(mx, my);
        const int i = static_cast<int>(std::upper_bound(radius, radius + 1900, r) - radius);
        if (i <= 0 || i >= 1899) continue;
        const double th = (i - 1 + (r - radius[i - 1]) / (radius[i] - radius[i - 1])) / 1000.0;
        if (th > c.theta_limit + 0.02) continue;
        const double s = r > 1e-12 ? std::sin(th) / r : 1.0, P[3] = {mx * s, my * s, std::cos(th)};
        double d[3], X[3], C[3];
        for (int a = 0; a < 3; ++a) { d[a] = c.R[a][0] * P[0] + c.R[a][1] * P[1] + c.R[a][2] * P[2]; C[a] = c.C[a] + at[a]; }
        const double t = Wall(C, d);
        for (int a = 0; a < 3; ++a) X[a] = C[a] + t * d[a];
        const double g = 40 + 100 * Blobs(X, 0.21, 7) + 70 * Blobs(X, 0.09, 8) + grain[rnd() % 4096];
        uint8_t* p = &img[((static_cast<size_t>(k) * H + v) * W + u) * ch];
        for (int a = 0; a < 3; ++a) p[a] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, g + 0.5)));
        if (ch == 4) p[3] = 255;
      }
  }
  return img;
}

// What the network would say about the room: 18 / range in the four windows
std::vector<float> Windows(const RigCalib& rig, const double at[3]) {
  std::vector<float> q(kWin);
  constexpr double pxr = f7::kPxd * kDeg;
  for (int k = 0; k < 4; ++k)
    for (int r = 0; r < f7::kWinH; ++r)
      for (int c = 0; c < f7::kWinW; ++c) {
        const double az = rig.cam[k].azimuth - (c - (f7::kWinW - 1) / 2.0) / pxr, el = f7::kElC + ((f7::kWinH - 1) / 2.0 - r) / pxr;
        const double d[3] = {std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)};
        const double C[3] = {rig.cam[k].C[0] + at[0], rig.cam[k].C[1] + at[1], rig.cam[k].C[2] + at[2]};
        q[(static_cast<size_t>(k) * f7::kWinH + r) * f7::kWinW + c] = static_cast<float>(f7::kK / Wall(C, d));
      }
  return q;
}

// Matches without pictures: points around the drone seen by the true rig, their rows by the rig of the file, with noise [deg] and a share of wrong ones
std::deque<CalibrationWatch::Match> Points(const RigCalib& file, const RigCalib& truth, int n, double noise, double wrong, std::mt19937& rnd, int sets = 10) {
  std::deque<CalibrationWatch::Match> out;
  const auto F = direct_map::PairFrames(file, f7::kAlphaC);
  std::uniform_real_distribution<double> u(0, 1);
  std::normal_distribution<double> g(0, noise / kDeg);
  for (int i = 0; i < n; ++i) {
    CalibrationWatch::Match m;
    m.pair = i % 4;
    m.time = i * sets / n;
    const direct_map::PairFrame& P = F[m.pair];
    const double phi = (u(rnd) - 0.5) * 100 / kDeg, al = (u(rnd) - 0.5) * 100 / kDeg, range = 0.6 / (0.03 + u(rnd));
    double X[3];
    for (int a = 0; a < 3; ++a)
      X[a] = 0.5 * (file.cam[P.cam[0]].C[a] + file.cam[P.cam[1]].C[a]) + range * (std::cos(phi) * (std::cos(al) * P.e[1][a] + std::sin(al) * P.e[2][a]) + std::sin(phi) * P.e[0][a]);
    float ang[2][2];
    for (int role = 0; role < 2; ++role) {
      const CameraCalib &t = truth.cam[P.cam[role]], &f = file.cam[P.cam[role]];
      double c[3], d[3], v[3] = {0, 0, 0};
      for (int a = 0; a < 3; ++a) c[a] = t.R[0][a] * (X[0] - t.C[0]) + t.R[1][a] * (X[1] - t.C[1]) + t.R[2][a] * (X[2] - t.C[2]);
      for (int a = 0; a < 3; ++a) d[a] = f.R[a][0] * c[0] + f.R[a][1] * c[1] + f.R[a][2] * c[2];
      for (int e = 0; e < 3; ++e) for (int a = 0; a < 3; ++a) v[e] += P.e[e][a] * d[a];
      ang[role][0] = static_cast<float>(std::atan2(v[0], std::hypot(v[1], v[2])));
      ang[role][1] = static_cast<float>(std::atan2(v[2], v[1]));
    }
    m.phi_l = ang[0][0]; m.al_l = ang[0][1]; m.phi_r = ang[1][0];
    m.al_r = ang[1][1] + static_cast<float>(u(rnd) < wrong ? (u(rnd) - 0.5) * 3 / kDeg : g(rnd));
    out.push_back(m);
  }
  return out;
}

// Largest difference [deg] between the turns found and the true ones, both without what the four have in common
double TurnError(const std::array<double, 12>& x, const double w[4][3]) {
  double worst = 0;
  for (int j = 0; j < 3; ++j) {
    double mx = 0, mw = 0;
    for (int k = 0; k < 4; ++k) { mx += x[3 * k + j] * kDeg / 4; mw += w[k][j] / 4; }
    for (int k = 0; k < 4; ++k) worst = std::max(worst, std::fabs(x[3 * k + j] * kDeg - mx - (w[k][j] - mw)));
  }
  return worst;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "calibration_watch_test <calibration file> [folder for a row map]\n"); return 100; }
  const std::string folder = argc > 2 ? argv[2] : ".";
  const RigCalib rig = LoadRigCalibration(argv[1], CalibOptions());
  const std::array<cv::Mat, 4> no_mask;
  const CalibrationWatch::Options opt;
  std::mt19937 rnd(5);
  const double none[4][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}};

  // 1. The fit alone: known turns, noise of 0.05 deg, 15 % wrong matches
  {
    const double one[4][3] = {{0, 0, 0}, {0, 0, 0}, {0.2, -0.25, 0.1}, {0, 0, 0}}, all[4][3] = {{0.1, 0.05, 0}, {-0.1, 0.2, 0.05}, {0, -0.15, -0.1}, {0.15, 0, 0.1}};
    const CalibrationWatch w(rig, no_mask, opt);
    double worst0 = 0, worst1 = 0, worst2 = 0, least = 9;
    bool right = true;
    for (int i = 0; i < 20; ++i) {
      const auto v0 = w.Judge(Points(rig, rig, 500, 0.05, 0.15, rnd)), v1 = w.Judge(Points(rig, Turned(rig, one), 500, 0.05, 0.15, rnd)), v2 = w.Judge(Points(rig, Turned(rig, all), 500, 0.05, 0.15, rnd));
      right = right && v0.judged && !v0.alarm && v1.alarm && v1.plain.camera == 2 && v2.alarm;
      worst0 = std::max(worst0, v0.plain.shift_deg);
      least = std::min(least, std::min(v1.plain.shift_deg, v2.plain.shift_deg));
      worst1 = std::max(worst1, TurnError(v1.plain.turns, one));
      worst2 = std::max(worst2, TurnError(v2.plain.turns, all));
    }
    Check(right && worst0 < 0.02 && worst1 < 0.06 && worst2 < 0.06, "fit, 20 x 500 points",
          Text("no turn: shift at most %.4f deg; cam2 turned by 0.34 deg: named every time, turns right to %.3f deg; all four turned: right to %.3f deg; smallest shift of these %.3f deg", worst0, worst1, worst2, least));
  }

  // A camera that sits degrees off hardly finds matches: 20 in one of its pairs, none in the other. And a pair whose matches are all wrong (a hand in front of a camera)
  {
    const double far[4][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {1.6, 2.0, 0.3}};
    const CalibrationWatch w(rig, no_mask, opt);
    bool right = true;
    double least = 9, most = 0, turn = 0;
    for (int i = 0; i < 20; ++i) {
      auto few = [&](std::deque<CalibrationWatch::Match> v, bool noise) {
        std::deque<CalibrationWatch::Match> out;
        int n2 = 0;
        for (auto& m : v) {
          if (m.pair == 3 || (m.pair == 2 && ++n2 > (noise ? 60 : 20))) continue;
          if (m.pair == 2 && noise) m.al_r = m.al_l + static_cast<float>((static_cast<double>(rnd()) / rnd.max() - 0.5) * 6 / kDeg);
          out.push_back(m);
        }
        return out;
      };
      const auto a = w.Judge(few(Points(rig, Turned(rig, far), 800, 0.05, 0.15, rnd), false)), b = w.Judge(few(Points(rig, rig, 800, 0.05, 0.15, rnd), true));
      right = right && a.alarm && a.plain.clear() && a.plain.camera == 3 && b.judged && !b.alarm && b.plain.agree[2] == 0;
      least = std::min(least, a.plain.shift_deg);
      turn = std::max(turn, std::fabs(a.plain.turn_deg - 2.58));
      most = std::max(most, b.plain.shift_deg);
    }
    Check(right, "fit, one pair only sees the fault / a pair of wrong matches",
          Text("cam3 turned by 2.58 deg, 20 matches in one pair: named every time, angle right to %.2f deg, shift at least %.2f deg; 60 wrong matches in one pair: left out, shift at most %.4f deg", turn, least, most));
  }

  // 2. Pictures of a room, taken with cameras that are turned against the file, or not
  const double at[2][3] = {{0, 0, 0}, {0.8, -0.6, 0.2}};
  {
    const double turn[4][3] = {{0, 0, 0}, {0.1, 0.3, 0}, {0, 0, 0}, {0, 0, 0}}, far[4][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {1.0, 2.0, 0}};
    for (int ch = 3; ch <= 4; ++ch)
      for (const bool turned : {false, true}) {
        const RigCalib truth = Turned(rig, turned ? turn : none);
        CalibrationWatch w(rig, no_mask, opt);
        CalibrationWatch::Verdict early;
        for (int i = 0; i < 10; ++i) {
          const double here[3] = {at[1][0] * i / 9, at[1][1] * i / 9, at[1][2] * i / 9};
          const auto img = Pictures(truth, here, ch, rnd);
          const auto q = Windows(truth, here);
          w.Look(img.data(), ch, q.data(), std::vector<uint8_t>(kWin, 1).data(), std::vector<float>(kWin, 0.95f).data(), 100.0 + i);
          if (i == 3) early = w.Judge();
        }
        const auto v = w.Judge();
        const auto& f = v.plain;
        const double wrong = TurnError(f.turns, turned ? turn : none);
        const bool ok = v.judged && !early.judged && v.alarm == turned && wrong < 0.03 && (turned ? f.camera == 1 && std::fabs(f.turn_deg - 0.316) < 0.05 : f.shift_deg < 0.02) &&
                        v.with_shared && (turned || v.both.shift_deg < 0.05);
        Check(ok, turned ? "pictures, cam1 turned by 0.316 deg" : "pictures, right file",
              Text("%d channels, %d matches in %d sets, shift %.4f deg, turns right to %.3f deg, cam%d alone %.3f deg; %d places seen by three cameras, shift of the disparities %.4f deg; after 4 sets no verdict: %s", ch,
                   v.matches, v.sets, f.shift_deg, wrong, f.camera, f.turn_deg, v.shared, v.both.shift_deg, early.judged ? "NO" : "yes"));
      }

    // Turned about its vertical axis: the rows hardly move, the distances tell it
    for (int k = 0; k < 4; ++k)
      for (const double deg : {0.5, -0.5}) {
        double yaw[4][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        yaw[k][2] = deg;
        const RigCalib truth = Turned(rig, yaw);
        CalibrationWatch w(rig, no_mask, opt);
        const auto img = Pictures(truth, at[1], 4, rnd);
        const auto q = Windows(truth, at[1]);
        for (int i = 0; i < 10; ++i) w.Look(img.data(), 4, q.data(), std::vector<uint8_t>(kWin, 1).data(), std::vector<float>(kWin, 0.95f).data(), i);
        const auto v = w.Judge();
        Check(v.alarm && v.with_shared && v.both.shift_deg > 0.2 && TurnError(v.both.turns, yaw) < 0.1, "pictures, one camera turned about its vertical axis",
              Text("cam%d by %+.1f deg: rows shifted by %.3f deg, disparities by %.3f deg from %d places seen by three cameras; turns right to %.3f deg; cam%d alone %.3f deg%s", k, deg, v.plain.shift_deg,
                   v.both.shift_deg, v.shared, TurnError(v.both.turns, yaw), v.both.camera, v.both.turn_deg, v.both.clear() ? " (named)" : ""));
      }

    CalibrationWatch w(rig, no_mask, opt);
    const RigCalib truth = Turned(rig, far);
    const auto img = Pictures(truth, at[1], 4, rnd);
    const auto q = Windows(truth, at[1]);
    for (int i = 0; i < 10; ++i) w.Look(img.data(), 4, q.data(), std::vector<uint8_t>(kWin, 1).data(), std::vector<float>(kWin, 0.95f).data(), i);
    const auto v = w.Judge();
    Check(v.alarm && v.plain.clear() && v.plain.camera == 3 && std::fabs(v.plain.turn_deg - 2.236) < 0.1, "pictures, cam3 turned by 2.24 deg",
          Text("%d / %d / %d / %d matches of the pairs agree, shift %.3f deg, cam%d alone %.3f deg", v.plain.agree[0], v.plain.agree[1], v.plain.agree[2], v.plain.agree[3], v.plain.shift_deg, v.plain.camera, v.plain.turn_deg));
  }

  // One look alone does not count: the verdicts of hold_s seconds have to agree. '1' alarm, '0' none, '.' no verdict; the answer after every look (one per second)
  {
    using Says = CalibrationWatch::Says;
    auto said = [&](const std::string& looks, double every) {
      CalibrationWatch w(rig, no_mask, opt);
      std::string out;
      for (size_t i = 0; i < looks.size(); ++i) {
        CalibrationWatch::Verdict v;
        v.judged = looks[i] != '.';
        v.alarm = looks[i] == '1';
        const Says a = w.Settle(v, i * every);
        out += a == Says::kNothing ? '-' : a == Says::kFits ? 'f' : 'X';
      }
      return out;
    };
    struct Case { const char *looks, *answer; double every; };
    const Case cases[] = {{"....11111111", "-----------X", 1},                                   // wrong from the start: 8 looks
                          {"....00000000111110000000", "-----------fffffffffffff", 1},           // five high looks of a good file: nothing happens
                          {"0000000011111111", "-------ffffffffX", 0.99},                         // changed in flight (looks a little closer)
                          {"111111110000000010", "-------XXXXXXXXfff", 1},                       // and back
                          {"1....................1", "----------------------", 1},                 // two looks far apart do not count
                          {"1......1....1....1....11", "----------------------XX", 1},             // a few in the dark do, from the fifth on
                          {"1111111111111111111111111111", "--------------------------XX", 0.25}}; // looks closer together: as many seconds
    std::string wrong;
    for (const Case& c : cases) if (said(c.looks, c.every) != c.answer) wrong += std::string(" ") + c.looks + " -> " + said(c.looks, c.every);
    Check(wrong.empty(), "only looks that agree for several seconds count", wrong.empty() ? "7 cases" : wrong);
  }

  // 3. Silent when there is nothing to judge by
  {
    const auto q = Windows(rig, at[0]);
    const std::vector<uint8_t> one(kWin, 1);
    const std::vector<float> sure(kWin, 0.95f), unsure(kWin, 0.5f), nan(kWin, std::numeric_limits<float>::quiet_NaN());
    const auto img = Pictures(rig, at[0], 3, rnd);
    const size_t each = img.size() / 4;
    auto run = [&](const std::vector<uint8_t>& pic, const std::vector<float>& range, const std::vector<float>& trust) {
      CalibrationWatch w(rig, no_mask, opt);
      for (int i = 0; i < 12; ++i) w.Look(pic.data(), 3, range.data(), one.data(), trust.data(), i);
      return w.Judge();
    };
    std::vector<uint8_t> black(img.size(), 0), grey(img.size()), covered = img;
    for (uint8_t& p : grey) p = static_cast<uint8_t>(90 + rnd() % 5);
    std::fill(covered.begin() + each, covered.begin() + 2 * each, 3);
    const auto a = run(black, q, sure), b = run(grey, q, sure), c = run(img, q, unsure), d = run(img, nan, sure), e = run(img, q, nan), f = run(covered, q, sure);
    Check(!a.judged && !b.judged && !c.judged && !d.judged && !e.judged && a.matches + b.matches + c.matches + d.matches + e.matches == 0, "silent",
          Text("matches with black pictures %d, a grey wall with noise %d, no trust %d, broken numbers %d / %d", a.matches, b.matches, c.matches, d.matches, e.matches));
    std::vector<uint8_t> other = img;                                          // something else in front of cam1, with as much texture as the room
    const auto strange = Pictures(rig, at[1], 3, rnd);
    std::copy(strange.begin() + 3 * each, strange.end(), other.begin() + each);
    const auto g = run(other, q, sure);
    Check(!g.alarm && g.judged && g.plain.agree[0] + g.plain.agree[1] == 0, "one camera sees something else",
          Text("%d / %d matches in its two pairs, none that agree; shift of the others %.4f deg, no alarm", g.per_pair[0], g.per_pair[1], g.plain.shift_deg));
    Check(!f.alarm && f.per_pair[0] == 0 && f.per_pair[1] == 0 && f.matches > 250, "one covered camera",
          Text("cam1 covered: %d / %d matches in its two pairs, %d in the others, shift %.4f deg, no alarm", f.per_pair[0], f.per_pair[1], f.per_pair[2] + f.per_pair[3], f.plain.shift_deg));
    std::string said;                                                          // the topics of two cameras exchanged: the pair that is left is no verdict, however many matches it has
    CalibrationWatch::Options many = opt;
    many.places = 4 * opt.places;
    for (int x = 0; x < 6; ++x) {
      const int m = x < 4 ? x : x - 4, n = x < 4 ? (x + 1) % 4 : x - 2;
      std::vector<uint8_t> mixed = img;
      std::copy(img.begin() + m * each, img.begin() + (m + 1) * each, mixed.begin() + n * each);
      std::copy(img.begin() + n * each, img.begin() + (n + 1) * each, mixed.begin() + m * each);
      CalibrationWatch w(rig, no_mask, many);
      for (int i = 0; i < 12; ++i) w.Look(mixed.data(), 3, q.data(), one.data(), sure.data(), i);
      const auto v = w.Judge();
      if (v.judged || (x < 4 && v.matches < 250)) said += Text(" cam%d with cam%d: %s, %d matches;", m, n, v.judged ? "JUDGED" : "too few", v.matches);
    }
    Check(said.empty(), "no verdict when two cameras are exchanged", said.empty() ? "all 6 ways, in 4 of them one pair still has more than 250 matches" : said);
    CalibrationWatch w(rig, no_mask, opt);
    for (int i = 0; i < 12; ++i) w.Look(img.data(), 3, q.data(), one.data(), sure.data(), i);
    const size_t full = w.matches().size();
    w.Look(black.data(), 3, q.data(), one.data(), sure.data(), 21.0);
    const size_t left = w.matches().size();
    w.Look(black.data(), 3, q.data(), one.data(), sure.data(), 22.5);
    const size_t gone = w.matches().size();
    for (int i = 0; i < 3; ++i) w.Look(img.data(), 3, q.data(), one.data(), sure.data(), 23 + i);
    w.Look(img.data(), 3, q.data(), one.data(), sure.data(), 2.0);             // the clock was set back
    Check(full > 400 && left == 0 && gone == 0 && w.Judge().sets == 1, "window of 10 s", Text("%zu matches; 10 s later %zu; after the clock was set back %d set", full, left, w.Judge().sets));
  }

  // 4. The row map: what a good file leaves near the edge of the lens
  {
    auto field = [](const CalibrationWatch::Match& m) { return (0.12 * std::pow(m.phi_l, 3) - 0.10 * m.al_l * m.al_l * (m.pair % 2 ? 1 : -1) + 0.05 * m.al_l) / 0.8; };   // [deg]
    auto bent = [&](std::deque<CalibrationWatch::Match> v) { for (auto& m : v) m.al_r += static_cast<float>(field(m) / kDeg); return v; };
    CalibrationWatch w(rig, no_mask, opt);
    const auto many = bent(Points(rig, rig, 6000, 0.05, 0.10, rnd, 100));
    const RowMap made = w.MakeMap(std::vector<CalibrationWatch::Match>(many.begin(), many.end()));
    const std::string file = folder + "/calibration_watch_test.row_map.yaml";
    const std::string saved = made.Save(file, argv[1]);
    RowMap map;
    const std::string loaded = map.Load(file);
    double lost = 0;
    for (int p = 0; p < 4; ++p) for (int i = 0; i < RowMap::kNodes; ++i) lost = std::max(lost, std::fabs(map.deg[p][i] - made.deg[p][i]));
    Check(saved.empty() && loaded.empty() && lost < 1e-5 && map.rig == CalibrationWatch::RigSum(rig) && map.sets == 100, "row map written and read", Text("%s%s largest change %.1e deg, %d matches of %d sets", saved.c_str(), loaded.c_str(), lost, map.matches, map.sets));
    const auto before = w.Judge(bent(Points(rig, rig, 600, 0.05, 0.10, rnd)));
    const std::string used = w.UseMap(map);
    const auto after = w.Judge(bent(Points(rig, rig, 600, 0.05, 0.10, rnd)));
    const double small[4][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0.1, 0.15, 0}}, big[4][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0.2, 0.3, 0}};
    const auto turned = w.Judge(bent(Points(rig, Turned(rig, small), 600, 0.05, 0.10, rnd)));
    Check(used.empty() && !before.with_map && after.with_map && after.map.rows_deg < 0.8 * before.plain.rows_deg && after.map.shift_deg < 0.02 && !after.alarm && turned.map.camera == 3 && turned.map.shift_deg > 0.05,
          "judged against the row map",
          Text("median row difference %.4f -> %.4f deg, shift %.4f -> %.4f deg; cam3 turned by 0.18 deg: %.4f deg", before.plain.rows_deg, after.map.rows_deg, before.plain.shift_deg, after.map.shift_deg, turned.map.shift_deg));
    // a map made with a wrong file must not hide that
    const auto bad = Points(rig, Turned(rig, big), 6000, 0.05, 0.10, rnd, 100);
    CalibrationWatch w2(rig, no_mask, opt);
    w2.UseMap(w2.MakeMap(std::vector<CalibrationWatch::Match>(bad.begin(), bad.end())));
    const auto hidden = w2.Judge(Points(rig, Turned(rig, big), 600, 0.05, 0.10, rnd));
    Check(hidden.with_map && hidden.map.shift_deg < 0.03 && hidden.alarm, "a row map made with a wrong file", Text("shift against it %.4f deg, without it %.4f deg: alarm all the same", hidden.map.shift_deg, hidden.plain.shift_deg));
    const std::string other = CalibrationWatch(Turned(rig, small), no_mask, opt).UseMap(map);
    std::string damaged;
    { std::ofstream(folder + "/calibration_watch_test.damaged.yaml") << "row_map: 1\nrig: \"0\"\nmatches: 5\nsets: 1\ndeg: [[1, 2], [3]]\nsupport: []\n"; }
    damaged = RowMap().Load(folder + "/calibration_watch_test.damaged.yaml");
    const std::string missing = RowMap().Load(folder + "/calibration_watch_test.not_there.yaml");
    Check(!other.empty() && !damaged.empty() && !missing.empty(), "refused", "a map of another calibration (" + other + "), a damaged one, a missing one");
  }

  // 5. The same input gives the same answer
  {
    const auto img = Pictures(rig, at[1], 3, rnd);
    const auto q = Windows(rig, at[1]);
    const std::vector<uint8_t> one(kWin, 1);
    const std::vector<float> sure(kWin, 0.95f);
    double s[2];
    for (double& x : s) {
      CalibrationWatch w(rig, no_mask, opt);
      for (int i = 0; i < 8; ++i) w.Look(img.data(), 3, q.data(), one.data(), sure.data(), i);
      x = w.Judge().plain.shift_deg;
    }
    Check(s[0] == s[1] && s[0] > 0, "repeatable", Text("%.17g twice", s[0]));
  }

  // 6. The lens terms that belong to a calibration are found beside it
  {
    const std::string stiff = folder + "/flight_stiffness.env", terms = folder + "/lens_terms.env", chain = folder + "/chain.yaml";
    std::remove(stiff.c_str());
    std::remove(terms.c_str());
    auto write = [](const std::string& file, const char* text) { std::ofstream(file) << text; };
    std::string said = LensTermsBeside(chain).empty() ? "" : " found without a file";
    write(terms, "0.001,0.002,0;0.001,0.002,0;0.001,0.002,0;0.001,0.002,0\n");
    write(stiff, "OV_ACC_NOISE='0.1'\n");
    if (LensTermsBeside(chain) != terms) said += " lens_terms.env not found beside a flight_stiffness.env without lens terms: " + LensTermsBeside(chain);
    write(stiff, "OV_ACC_NOISE='0.1'\nOV_NONRADIAL='0.003,0.002,0;0.001,0.002,0;0.001,0.002,0;0.001,0.002,0'\n");
    if (LensTermsBeside(chain) != stiff) said += " flight_stiffness.env not found";
    CalibOptions with;
    with.lens_terms_file = LensTermsBeside(chain);
    if (LoadRigCalibration(argv[1], with).cam[0].p1 != 0.003) said += " not read";
    std::remove(stiff.c_str());
    std::remove(terms.c_str());
    Check(said.empty(), "lens terms beside the calibration file", said.empty() ? "none, lens_terms.env, flight_stiffness.env with and without them" : said);
  }
  std::printf("%d checks failed\n", failed);
  return failed;
}
