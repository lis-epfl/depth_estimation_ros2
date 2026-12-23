// Test of the rule of wait_for_pose (pose_wait.hpp) with simulated poses and simulated time: no ROS, no GPU.   pose_wait_test
// One line per check; the exit code is the number of checks that failed.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "depth_estimation_ros2/pose_wait.hpp"

using namespace depth_estimation;

namespace {

int failed = 0;

struct Pose { double at, stamp; };                                             // [s] when it arrives, and its stamp
struct Cloud { double stamp, finished, sent; bool used, would; size_t held; PoseWait::Poses says; };   // used: the map builder had its pose when it came; would: without waiting

int64_t Ns(double t) { return std::llround(t * 1e9) + 1000000000000; }

// The publishing thread of the node: clouds are finished `node` after their stamp (cameras 49 ms, node 37 ms, now and then up to 18 ms more) and go out as SendHeld() does it
std::vector<Cloud> Fly(std::vector<Pose> poses, double rate = 15, double node = 0.086, double seconds = 30, std::function<double(double)> clock = [](double t) { return t; }) {
  std::sort(poses.begin(), poses.end(), [](const Pose& a, const Pose& b) { return a.at < b.at; });
  std::mt19937 rnd(1);
  std::normal_distribution<double> jitter(0, 0.004);
  PoseWait wait;
  std::vector<Cloud> out;
  std::deque<Cloud> held;
  size_t p = 0, k = 0;
  const size_t n = static_cast<size_t>(seconds * rate);
  std::vector<double> finished(n);
  for (size_t i = 0; i < n; ++i) finished[i] = std::max(static_cast<double>(i) / rate + node + std::min(0.018, std::abs(jitter(rnd))), i ? finished[i - 1] : 0);
  const double longest = 1e-9 * static_cast<double>(PoseWait::kLongest);
  std::vector<Pose> known;                                                     // what the map builder has got
  const auto has = [&known](double stamp, double t) { return std::any_of(known.begin(), known.end(), [=](const Pose& q) { return q.at > t - 2 && Ns(q.stamp) >= Ns(stamp) && q.stamp < stamp + 5; }); };
  while (k < n || !held.empty()) {
    const double tp = p < poses.size() ? poses[p].at : 1e9, tc = k < n ? finished[k] : 1e9, te = held.empty() ? 1e9 : held.front().finished + longest, t = std::min({tp, tc, te});
    if (tp <= t) {
      wait.Heard(Ns(poses[p].stamp), Ns(poses[p].at));
      known.push_back(poses[p++]);
      if (known.size() > 3000) known.erase(known.begin(), known.begin() + 1000);
    } else if (tc <= t) {
      const double stamp = clock(static_cast<double>(k++) / rate);
      held.push_back({stamp, t, 0, false, has(stamp, t), 0, PoseWait::Poses::kThere});
    }
    while (!held.empty()) {
      const bool in_vain = wait.Misses(Ns(held.front().stamp));
      if (in_vain && t < held.front().finished + longest) break;
      Cloud c = held.front();
      c.held = held.size() - 1;
      held.pop_front();
      c.sent = t;
      c.used = has(c.stamp, t);
      c.says = wait.Judge(Ns(c.stamp), in_vain);
      out.push_back(c);
    }
  }
  return out;
}

std::vector<Pose> Stream(double per_second, std::function<double()> late, double from = 0, double to = 31, double off = 0) {
  std::vector<Pose> v;
  for (double t = from - 0.3; t < to; t += 1 / per_second) v.push_back({t + late(), t + off});
  return v;
}

void Check(const char* what, const std::vector<Cloud>& c, std::function<bool(const std::vector<Cloud>&, double used, double longest)> ok) {
  double used = 0, would = 0, longest = 0, sum = 0;
  size_t held = 0;
  bool order = true;
  for (size_t i = 0; i < c.size(); ++i) {
    used += c[i].used;
    would += c[i].would;
    longest = std::max(longest, 1e3 * (c[i].sent - c[i].finished));
    sum += 1e3 * (c[i].sent - c[i].finished);
    held = std::max(held, c[i].held);
    order &= i == 0 || (c[i].sent >= c[i - 1].sent && c[i].finished >= c[i - 1].finished);
  }
  const double n = static_cast<double>(c.size());
  const bool good = order && longest <= 1e-6 * PoseWait::kLongest + 0.001 && ok(c, used / n, longest);
  std::printf("%s  %s: %.0f of %.0f clouds with their pose (without waiting %.0f), waited %.1f ms on average, %.1f at most, %zu behind the oldest at most\n", good ? "PASS" : "FAIL", what, used, n, would, sum / n, longest, held);
  failed += !good;
}

size_t Say(const std::vector<Cloud>& c, PoseWait::Poses p, double from = 0, double to = 1e9) { return static_cast<size_t>(std::count_if(c.begin(), c.end(), [&](const Cloud& x) { return x.says == p && x.finished >= from && x.finished < to; })); }

}  // namespace

int main() {
  using P = PoseWait::Poses;
  std::mt19937 rnd(3);
  std::uniform_real_distribution<double> mocap(0.0065, 0.016), odometry(0.064, 0.167), planner(0.001, 0.006);
  const auto quick = [&] { return mocap(rnd); };
  const auto late = [&] { return odometry(rnd); };
  // 1. The motion capture: the pose is there first, no cloud waits at all; on a desktop computer the cloud is the first one
  Check("motion capture, 240 poses per second, on a drone", Fly(Stream(240, quick)), [](auto& c, double used, double longest) { return used == 1 && longest == 0 && Say(c, P::kThere) == c.size(); });
  Check("the same on a desktop computer (cloud 14 ms after its pictures)", Fly(Stream(240, quick), 30, 0.014), [](auto&, double used, double longest) { return used == 1 && longest < 20; });
  // 2. Late or rare poses
  for (const double rate : {15.0, 30.0}) Check("one pose per picture set, 64 to 167 ms late", Fly(Stream(30, late), rate), [](auto& c, double used, double) { return used > 0.998 && Say(c, P::kThere) == c.size(); });
  Check("9 poses per second, 64 to 167 ms late", Fly(Stream(8.7, late)), [](auto& c, double used, double) { return used > 0.98 && Say(c, P::kThere) == c.size(); });
  Check("10 poses per second, at once", Fly(Stream(10, [&] { return planner(rnd); })), [](auto&, double used, double longest) { return used == 1 && longest < 30; });
  // 3. Poses that no cloud can wait for: all of them wait, none for longer than the longest wait, and the log says it
  Check("240 poses per second, 0.4 s late", Fly(Stream(240, [] { return 0.4; })), [](auto& c, double used, double) { return used == 0 && Say(c, P::kLate) > c.size() - 20; });
  // 4. No poses at all; they stop for a second; they begin after 5 s
  Check("no poses", Fly({}), [](auto& c, double, double longest) { return longest == 0 && Say(c, P::kNone) == c.size() - 20 && Say(c, P::kUnknown) == 20; });
  {
    std::vector<Pose> v = Stream(240, quick, 0, 10), w = Stream(240, quick, 11.3);
    v.insert(v.end(), w.begin(), w.end());
    Check("the poses stop from second 10 to 11", Fly(v), [](auto& c, double used, double) {
      for (const Cloud& x : c) if (x.stamp > 10.7 && x.sent > x.finished) return false;   // (from 0.5 s after the last pose on no cloud waits, but the older ones go first)
      return used > 1 - 16.0 / 450 && Say(c, P::kOld, 10.5, 11.1) >= 5 && Say(c, P::kOld, 11.2) == 0;
    });
  }
  Check("the poses begin after 5 s", Fly(Stream(240, quick, 5.3)), [](auto& c, double used, double) { return used >= 374.0 / 450 && Say(c, P::kNone) > 40 && Say(c, P::kNone, 5.1) == 0; });
  // 5. Another clock: 10 s behind, 10 s ahead. No cloud waits
  Check("pose stamps 10 s behind", Fly(Stream(240, quick, 0, 31, -10)), [](auto& c, double, double longest) { return longest == 0 && Say(c, P::kOld) == c.size(); });
  Check("pose stamps 10 s ahead", Fly(Stream(240, quick, 0, 31, 10)), [](auto& c, double, double longest) { return longest == 0 && Say(c, P::kAhead) == c.size(); });
  // 6. The clock of cameras and poses is set back by 8 s: a second later the poses are waited for as before
  {
    std::vector<Pose> v = Stream(30, late);
    for (Pose& p : v) if (p.stamp > 15) p.stamp -= 8;
    Check("the clock is set back by 8 s", Fly(v, 15, 0.086, 30, [](double t) { return t > 15 ? t - 8 : t; }), [](auto& c, double used, double) { return used > 0.96 && Say(c, P::kOld, 16.5) + Say(c, P::kAhead, 16.5) == 0; });
  }
  // 7. A second source of the same frame, 0.55 s behind; stamps of zero in between: no cloud waits whose pose is there
  {
    std::vector<Pose> v = Stream(240, quick), w = Stream(240, quick, 0, 31, -0.55);
    v.insert(v.end(), w.begin(), w.end());
    for (double t = 0; t < 31; t += 0.01) v.push_back({t, -1000});
    Check("a second source that is behind, and stamps of zero", Fly(v), [](auto& c, double used, double longest) { return used == 1 && longest == 0 && Say(c, P::kThere) == c.size(); });
  }
  std::printf("%d checks failed\n", failed);
  return failed;
}
