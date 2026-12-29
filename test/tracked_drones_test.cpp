// tracked_drones.hpp: the drones that are cut out of a cloud, against the map builder's own rule (MapBuilder::TrackedCallback and CutDrone, written out here once more as the model)
//   g++ -std=c++17 -O2 -Wall -Wextra -Iinclude test/tracked_drones_test.cpp -o /tmp/tracked_drones_test && /tmp/tracked_drones_test
#include <cstdio>
#include <random>

#include "depth_estimation_ros2/tracked_drones.hpp"

using depth_estimation::TrackedDrones;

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

// the map builder's code, with its names
struct Model {
  std::vector<std::string> gated_frames_;
  double tracked_timeout_s_ = 0.5, tracked_time_ = -1e18;
  std::map<std::string, double> tracked_since_;
  void TrackedCallback(const std::string& data, double now) {
    std::map<std::string, double> since;
    std::istringstream in(data);
    std::string frame;
    const bool fresh = now - tracked_time_ <= tracked_timeout_s_;
    while (in >> frame) {
      const bool jumped = !frame.empty() && frame.back() == '!';
      if (jumped) frame.pop_back();
      const auto it = tracked_since_.find(frame);
      since[frame] = (fresh && !jumped && it != tracked_since_.end()) ? it->second : now;
    }
    tracked_since_ = since;
    tracked_time_ = now;
  }
  bool CutDrone(const std::string& frame, double cloud_stamp, double now) const {
    if (std::find(gated_frames_.begin(), gated_frames_.end(), frame) == gated_frames_.end()) return true;
    if (now - tracked_time_ > tracked_timeout_s_) return false;
    const auto it = tracked_since_.find(frame);
    return it != tracked_since_.end() && cloud_stamp >= it->second;
  }
};

int main() {
  // by hand
  TrackedDrones t;
  CHECK(t.Cut("nxt3", 10.0, 10.1), "a drone that is not gated is not cut out");
  t.Set({"nxt3", "nxt6"}, 0.5);
  CHECK(t.Count() == 2 && t.Gated("nxt3") && !t.Gated("nxt10"), "the gated frames are not kept");
  CHECK(!t.Cut("nxt3", 10.0, 10.1), "a gated drone is cut out before any list has come");
  CHECK(t.Cut("nxt10", 10.0, 10.1), "a drone that is not gated is not cut out beside gated ones");
  t.Heard("nxt3 nxt6", 20.0);
  CHECK(!t.Cut("nxt3", 19.95, 20.05), "a cloud from before the lock has the drone cut out");
  CHECK(t.Cut("nxt3", 20.0, 20.05) && t.Cut("nxt6", 20.02, 20.05), "a tracked drone is not cut out");
  t.Heard("nxt3", 20.1);
  CHECK(t.Cut("nxt3", 20.05, 20.15) && !t.Cut("nxt6", 20.05, 20.15), "a drone that left the list is still cut out, or one that stayed is not");
  t.Heard("nxt3 nxt6", 20.2);
  CHECK(t.Cut("nxt3", 20.05, 20.25) && !t.Cut("nxt6", 20.15, 20.25) && t.Cut("nxt6", 20.2, 20.25), "a drone that came back does not start anew");
  t.Heard("nxt3! nxt6", 20.3);
  CHECK(!t.Cut("nxt3", 20.25, 20.35) && t.Cut("nxt3", 20.3, 20.35) && t.Cut("nxt6", 20.25, 20.35), "a jump does not start the drone anew");
  CHECK(!t.Cut("nxt3", 20.7, 20.81) && t.Cut("nxt10", 20.7, 20.81), "a list older than the timeout still counts");
  t.Heard("nxt3 nxt6", 21.0);
  CHECK(!t.Cut("nxt6", 20.9, 21.05) && t.Cut("nxt6", 21.0, 21.05), "after a gap the frames do not start anew");
  t.Heard("", 21.1);
  CHECK(!t.Cut("nxt3", 21.1, 21.15), "an empty list leaves a drone tracked");
  // at random against the model
  std::mt19937 g(5);
  std::uniform_real_distribution<double> u(0, 1);
  const char* names[4] = {"nxt1", "nxt3", "nxt6", "nxt10"};
  long differ = 0, cut = 0, kept = 0;
  for (int run = 0; run < 200; ++run) {
    TrackedDrones d;
    Model m;
    std::vector<std::string> gated;
    for (const char* n : names)
      if (u(g) < 0.6) gated.push_back(n);
    m.gated_frames_ = gated;
    m.tracked_timeout_s_ = 0.2 + 0.6 * u(g);
    d.Set(gated, m.tracked_timeout_s_);
    double now = 100;
    for (int step = 0; step < 300; ++step) {
      now += u(g) < 0.05 ? 1.5 * u(g) : 0.1 * u(g);
      if (u(g) < 0.5) {
        std::string list;
        for (const char* n : names)
          if (u(g) < 0.7) list += std::string(list.empty() ? "" : " ") + n + (u(g) < 0.1 ? "!" : "");
        m.TrackedCallback(list, now);
        d.Heard(list, now);
      }
      for (const char* n : names) {
        const double stamp = now - 0.3 * u(g);
        const bool a = m.CutDrone(n, stamp, now), b = d.Cut(n, stamp, now);
        differ += a != b;
        (a ? cut : kept) += 1;
      }
    }
  }
  CHECK(differ == 0, "%ld decisions differ from the map builder's rule", differ);
  CHECK(cut > 20000 && kept > 20000, "the random runs are one-sided: %ld cut out, %ld left in", cut, kept);
  std::printf("tracked_drones_test: %d passed, %d failed\n", passed, failed);
  return failed != 0;
}
