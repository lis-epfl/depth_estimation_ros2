// map_cloud.hpp against a map builder that counts as the fleet's does (December 2026): the cloud into its frame with float arithmetic, voxel = (p - origin) / size truncated, a voxel
// with a point ends rays, a voxel with min_points or more is "seen occupied".
//   g++ -std=c++17 -O2 -Wall -Wextra -Iinclude test/map_cloud_test.cpp -o /tmp/map_cloud_test && /tmp/map_cloud_test
#include <cstdio>
#include <map>
#include <random>
#include <tuple>

#include "depth_estimation_ros2/map_cloud.hpp"

using depth_estimation::MapCloud;
using depth_estimation::MapCloudOptions;
using depth_estimation::MapPose;

static int failed = 0, passed = 0;
#define CHECK(c, ...)                         \
  do {                                        \
    if (c) {                                  \
      ++passed;                               \
    } else {                                  \
      ++failed;                               \
      std::printf("FAILED line %d: ", __LINE__); \
      std::printf(__VA_ARGS__);               \
      std::printf("\n");                      \
    }                                         \
  } while (0)

typedef std::tuple<long, long, long> Vox;

static MapPose Pose(std::mt19937& g, double x, double y, double z) {
  std::uniform_real_distribution<double> u(-1, 1);
  const double yaw = 3.1 * u(g), pitch = 0.3 * u(g), roll = 0.3 * u(g);
  const double cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch), cr = std::cos(roll), sr = std::sin(roll);
  MapPose p{{cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, -sp, cp * sr, cp * cr}, {x, y, z}};
  return p;
}
static void World(const MapPose& p, const float* b, double* w) {
  for (int a = 0; a < 3; ++a) w[a] = p.R[3 * a] * b[0] + p.R[3 * a + 1] * b[1] + p.R[3 * a + 2] * b[2] + p.t[a];
}
// a point of the map's frame back into the cloud's frame. guard: it keeps 2 mm away from every voxel border (so that float rounding cannot move it into a neighbour); without it
// some points are put right onto a border
static bool g_guard = true;
static void Body(const MapPose& p, double* w, double voxel, float* b) {
  for (int a = 0; a < 3 && g_guard; ++a) {
    const double f = w[a] / voxel - std::floor(w[a] / voxel);
    if (f < 0.02) w[a] += (0.02 - f) * voxel;
    if (f > 0.98) w[a] -= (f - 0.98) * voxel;
  }
  static unsigned n = 0;
  if (!g_guard && ++n % 7 == 0) w[n % 3] = std::round(w[n % 3] / voxel) * voxel + (n % 2 ? 1e-7 : -1e-7);   // right beside a border
  const double c[3] = {w[0] - p.t[0], w[1] - p.t[1], w[2] - p.t[2]};
  for (int a = 0; a < 3; ++a) b[a] = static_cast<float>(p.R[a] * c[0] + p.R[3 + a] * c[1] + p.R[6 + a] * c[2]);
}
static Vox Exact(const double* w, double voxel) { return Vox(std::lround(std::floor(w[0] / voxel)), std::lround(std::floor(w[1] / voxel)), std::lround(std::floor(w[2] / voxel))); }
// the fleet's map builder: float matrix, float origin, truncation
static bool Builder(const MapPose& p, const float* b, double voxel, const double* range, Vox* v) {
  float R[9], t[3];
  for (int k = 0; k < 9; ++k) R[k] = static_cast<float>(p.R[k]);
  for (int a = 0; a < 3; ++a) t[a] = static_cast<float>(p.t[a]);
  const float w[3] = {R[0] * b[0] + R[1] * b[1] + R[2] * b[2] + t[0], R[3] * b[0] + R[4] * b[1] + R[5] * b[2] + t[1], R[6] * b[0] + R[7] * b[1] + R[8] * b[2] + t[2]};
  long idx[3];
  for (int a = 0; a < 3; ++a) {
    const double origin = std::floor((p.t[a] - range[a] / 2) / voxel) * voxel;
    const int dim = static_cast<int>(std::floor(range[a] / voxel));
    const float o = static_cast<float>(origin), hi = o + dim * static_cast<float>(voxel);
    if (w[a] < o || w[a] >= hi) return false;
    const int i = static_cast<int>((w[a] - o) * (1.0f / static_cast<float>(voxel)));
    if (i >= dim) return false;
    idx[a] = std::lround(origin / voxel) + i;
  }
  *v = Vox(idx[0], idx[1], idx[2]);
  return true;
}

int main() {
  std::mt19937 g(7);
  std::uniform_real_distribution<double> u(-1, 1);
  const double range[3] = {10.0, 10.0, 4.0};
  MapCloud mc;
  for (int run = 0; run < 40; ++run) {
    MapCloudOptions opt;
    if (run % 5 == 3) opt.min_points = 3;
    if (run % 7 == 5) opt.voxel = 0.2;
    const MapPose pose = Pose(g, 30 * u(g), 30 * u(g), 1.5 + u(g));
    // another drone 0.8 to 4.6 m away (inside the sorted part of the map), and readings on it and around it
    const int n_zones = run % 3;
    double zones[2][3];
    for (int k = 0; k < n_zones; ++k) {
      const double d = 0.8 + 1.9 * (u(g) + 1), az = 3.1 * u(g);
      zones[k][0] = pose.t[0] + d * std::cos(az);
      zones[k][1] = pose.t[1] + d * std::sin(az);
      zones[k][2] = pose.t[2] + 0.4 * u(g);
    }
    std::vector<float> readings, stops;
    std::vector<bool> zoned;
    const auto in_zone = [&](const double* w) {
      for (int k = 0; k < n_zones; ++k) {
        double los[3], d2 = 0, r[3], r2 = 0, al = 0;
        for (int a = 0; a < 3; ++a) { los[a] = zones[k][a] - pose.t[a]; d2 += los[a] * los[a]; r[a] = w[a] - zones[k][a]; r2 += r[a] * r[a]; }
        const double d = std::sqrt(d2);
        for (int a = 0; a < 3; ++a) al += r[a] * los[a] / d;
        if (std::fabs(al) < opt.zone_along + opt.zone_d2 * d2 && r2 - al * al < opt.zone_side * opt.zone_side) return true;
      }
      return false;
    };
    const auto add = [&](std::vector<float>* to, double x, double y, double z) {
      double w[3] = {x, y, z};
      float b[3];
      Body(pose, w, opt.voxel, b);
      to->insert(to->end(), b, b + 3);
    };
    for (int i = 0; i < 6000; ++i) {                                         // surfaces: clusters of readings, single ones, stops
      const double c[3] = {pose.t[0] + 7.5 * u(g), pose.t[1] + 7.5 * u(g), pose.t[2] + 3 * u(g)};
      const int kind = i % 4, n = kind == 0 ? 1 + static_cast<int>(6 * (u(g) + 1)) : 1;
      for (int j = 0; j < n; ++j) add(kind == 3 ? &stops : &readings, c[0] + 0.04 * u(g), c[1] + 0.04 * u(g), c[2] + 0.04 * u(g));
      if (kind == 1) add(&stops, c[0] + 0.03 * u(g), c[1] + 0.03 * u(g), c[2] + 0.03 * u(g));   // a stop beside a single reading
    }
    for (int k = 0; k < n_zones; ++k)
      for (int i = 0; i < 400; ++i) add(&readings, zones[k][0] + 0.25 * u(g), zones[k][1] + 0.25 * u(g), zones[k][2] + 0.15 * u(g));
    // what should come out, per voxel of the sorted part: readings that may mark, anything at all
    std::map<Vox, int> marks, any;
    const size_t nr = readings.size() / 3, ns = stops.size() / 3;
    size_t zone_readings = 0;
    for (size_t i = 0; i < nr + ns; ++i) {
      const float* b = i < nr ? &readings[3 * i] : &stops[3 * (i - nr)];
      double w[3];
      World(pose, b, w);
      const Vox v = Exact(w, opt.voxel);
      any[v] += 1;
      if (i < nr && !in_zone(w)) marks[v] += 1;
      if (i < nr && in_zone(w)) ++zone_readings;
    }
    std::vector<float> out(readings.size() + stops.size());
    MapCloud::Stats st;
    const MapCloud::Span span[2] = {{readings.data(), nr / 2}, {readings.data() + 3 * (nr / 2), nr - nr / 2}};
    const size_t n = mc.Run(span, 2, stops.data(), ns, pose, zones, n_zones, opt, out.data(), &st);
    CHECK(n <= nr + ns, "run %d: %zu points out of %zu", run, n, nr + ns);
    std::map<Vox, int> got;
    size_t inside = 0;
    for (size_t i = 0; i < n; ++i) {
      Vox v;
      if (!Builder(pose, &out[3 * i], opt.voxel, range, &v)) continue;
      got[v] += 1;
      ++inside;
    }
    // every voxel of the builder's window: marked exactly where the readings alone would mark it, and never without a point where something was
    long wrong_mark = 0, missing = 0, extra = 0, many = 0, voxels = 0;
    for (const auto& e : any) {
      double c[3] = {(std::get<0>(e.first) + 0.5) * opt.voxel, (std::get<1>(e.first) + 0.5) * opt.voxel, (std::get<2>(e.first) + 0.5) * opt.voxel};
      bool in_window = true;
      for (int a = 0; a < 3; ++a) {
        const double origin = std::floor((pose.t[a] - range[a] / 2) / opt.voxel) * opt.voxel;
        in_window &= c[a] > origin && c[a] < origin + std::floor(range[a] / opt.voxel) * opt.voxel;
      }
      if (!in_window) continue;
      ++voxels;
      const int m = marks.count(e.first) ? marks[e.first] : 0, o = got.count(e.first) ? got[e.first] : 0;
      if ((m >= opt.min_points) != (o >= opt.min_points)) ++wrong_mark;
      if (o == 0) ++missing;
      if (m >= opt.min_points && o != m) ++many;
      if (m < opt.min_points && o != 1) ++many;
    }
    for (const auto& e : got)
      if (!any.count(e.first)) ++extra;
    CHECK(voxels > 2000, "run %d: only %ld voxels in the window", run, voxels);
    CHECK(wrong_mark == 0, "run %d: %ld of %ld voxels marked differently from the readings alone", run, wrong_mark, voxels);
    CHECK(missing == 0, "run %d: %ld voxels with something in them got no point", run, missing);
    CHECK(many == 0, "run %d: %ld voxels with another number of points than their readings or one", run, many);
    CHECK(extra == 0, "run %d: %ld voxels got a point without holding anything", run, extra);
    CHECK(n_zones == 0 || (st.in_zone + 2 >= zone_readings && st.in_zone <= zone_readings + 2), "run %d: %zu readings in zones, %zu expected", run, st.in_zone, zone_readings);   // (a reading right on a zone's border may fall either way)
    CHECK(n_zones == 0 || st.in_zone >= 300, "run %d: only %zu readings in %d zones", run, st.in_zone, n_zones);
    // readings anywhere, also right on the borders of the voxels, and the cloud kept as 16-bit numbers of 0.25 mm (as the tests of round 40 keep it): what the map builder marks must be
    // what the cloud means to mark, i.e. the voxels that got more than their one point
    {
      g_guard = false;
      std::vector<float> r2, s2;
      for (int i = 0; i < 6000; ++i) {
        const double c[3] = {pose.t[0] + 4.5 * u(g), pose.t[1] + 4.5 * u(g), pose.t[2] + 1.8 * u(g)};
        const int kind = i % 4, m = kind == 0 ? 1 + static_cast<int>(6 * (u(g) + 1)) : 1;
        for (int j = 0; j < m; ++j) {
          double w[3] = {c[0] + 0.04 * u(g), c[1] + 0.04 * u(g), c[2] + 0.04 * u(g)};
          float b[3];
          Body(pose, w, opt.voxel, b);
          (kind == 3 ? s2 : r2).insert((kind == 3 ? s2 : r2).end(), b, b + 3);
        }
      }
      g_guard = true;
      std::vector<float> o2(r2.size() + s2.size());
      const MapCloud::Span sp{r2.data(), r2.size() / 3};
      const size_t m = mc.Run(&sp, 1, s2.data(), s2.size() / 3, pose, nullptr, 0, opt, o2.data());
      // the stage's own count of the readings per voxel, in exact arithmetic
      std::map<Vox, int> want;
      for (size_t i = 0; i < r2.size() / 3; ++i) {
        double w[3];
        World(pose, &r2[3 * i], w);
        want[Exact(w, opt.voxel)] += 1;
      }
      for (int stored = 0; stored < 2; ++stored) {
        std::map<Vox, int> got2;
        for (size_t i = 0; i < m; ++i) {
          float b[3] = {o2[3 * i], o2[3 * i + 1], o2[3 * i + 2]};
          if (stored)
            for (float& x : b) x = static_cast<float>(std::lround(x / 0.00025)) * 0.00025f;
          Vox v;
          if (Builder(pose, b, opt.voxel, range, &v)) got2[v] += 1;
        }
        long wrong = 0, marked = 0;
        for (const auto& e2 : got2) {
          const int w2 = want.count(e2.first) ? want[e2.first] : 0;
          marked += e2.second >= opt.min_points;
          if ((e2.second >= opt.min_points) != (w2 >= opt.min_points)) ++wrong;
        }
        CHECK(marked > 200, "run %d: only %ld voxels marked", run, marked);
        CHECK(wrong == 0, "run %d: with readings on the borders%s the map builder marks %ld voxels differently from the readings alone", run, stored ? ", stored at 0.25 mm," : "", wrong);
      }
    }
    // the same input gives the same cloud
    std::vector<float> again(out.size());
    const size_t n2 = mc.Run(span, 2, stops.data(), ns, pose, zones, n_zones, opt, again.data());
    CHECK(n2 == n && std::memcmp(out.data(), again.data(), 12 * n) == 0, "run %d: a second run gives another cloud", run);
    // outside the sorted part the readings stay as they are
    size_t far_in = 0, far_out = 0;
    for (size_t i = 0; i < nr; ++i) far_in += std::fabs(readings[3 * i]) > 7.6f || std::fabs(readings[3 * i + 1]) > 7.6f;
    for (size_t i = 0; i < n; ++i) far_out += std::fabs(out[3 * i]) > 7.6f || std::fabs(out[3 * i + 1]) > 7.6f;
    CHECK(far_out >= far_in, "run %d: %zu far readings in, %zu points out there", run, far_in, far_out);
  }
  // one case by hand: two readings in one voxel mark it, one reading and a stop do not, a stop alone gives the centre
  {
    MapCloudOptions opt;
    const MapPose pose{{1, 0, 0, 0, 1, 0, 0, 0, 1}, {0.03, 0.02, 1.0}};
    const float readings[] = {1.01f, 0.01f, 0.01f, 1.06f, 0.05f, 0.03f, 2.01f, 0.01f, 0.01f};
    const float stops[] = {2.05f, 0.04f, 0.02f, 3.01f, 0.01f, 0.01f, 3.04f, 0.06f, 0.03f};
    float out[18];
    const MapCloud::Span span{readings, 3};
    MapCloud::Stats st;
    const size_t n = mc.Run(&span, 1, stops, 3, pose, nullptr, 0, opt, out, &st);
    CHECK(n == 4, "by hand: %zu points instead of 4", n);
    CHECK(st.marking == 2 && st.single == 2, "by hand: %zu marking readings, %zu single points", st.marking, st.single);
    CHECK(n == 4 && std::fabs(out[6] - (2.05f - 0.03f)) < 1e-5 && std::fabs(out[7] - 0.03f) < 1e-5 && std::fabs(out[8] - 0.05f) < 1e-5, "by hand: the single point of the voxel at 2 m is not its centre");
    CHECK(n == 4 && std::fabs(out[9] - (3.05f - 0.03f)) < 1e-5, "by hand: the stops' voxel at 3 m did not get its centre");
  }
  std::printf("map_cloud_test: %d passed, %d failed\n", passed, failed);
  return failed != 0;
}
