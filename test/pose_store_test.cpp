// pose_store.hpp: the pose at a stamp between two heard ones, and another drone's place when its pose for the stamp has not come yet
//   g++ -std=c++17 -O2 -Wall -Wextra -Iinclude test/pose_store_test.cpp -o /tmp/pose_store_test && /tmp/pose_store_test
#include <cstdio>

#include "depth_estimation_ros2/pose_store.hpp"

using depth_estimation::MapPose;
using depth_estimation::PoseStore;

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

static const int64_t ms = 1000000;

int main() {
  PoseStore s;
  const double unit[4] = {0, 0, 0, 1};
  MapPose m;
  double p[3], carried = -1;
  CHECK(!s.At("nxt1", 0, &m) && !s.Place("nxt3", 0, p), "an empty store gives a pose");
  CHECK(s.Newest("nxt1") == INT64_MIN, "an empty store has a newest stamp");
  // the own frame: 100 poses per second, moving 1 m/s along x, turning about z at 1 rad/s
  for (int i = 0; i <= 50; ++i) {
    const double t = 0.01 * i, pos[3] = {t, 2.0, 1.5}, q[4] = {0, 0, std::sin(t / 2), std::cos(t / 2)};
    s.Add("nxt1", 1000 * ms + i * 10 * ms, pos, q);
  }
  CHECK(s.At("nxt1", 1000 * ms + 123 * ms, &m), "no pose inside the heard span");
  CHECK(std::fabs(m.t[0] - 0.123) < 1e-9 && std::fabs(m.t[1] - 2.0) < 1e-12, "position between two poses: %.6f", m.t[0]);
  CHECK(std::fabs(m.R[0] - std::cos(0.123)) < 1e-6 && std::fabs(m.R[3] - std::sin(0.123)) < 1e-6 && std::fabs(m.R[8] - 1) < 1e-12, "rotation between two poses: %.6f %.6f", m.R[0], m.R[3]);
  CHECK(s.At("nxt1", 1000 * ms + 500 * ms, &m) && std::fabs(m.t[0] - 0.5) < 1e-12, "the newest pose itself");
  CHECK(!s.At("nxt1", 1000 * ms + 501 * ms, &m), "a pose after the newest one (the map builder has none either)");
  CHECK(!s.At("nxt1", 999 * ms, &m), "a pose before the first one");
  CHECK(s.Newest("nxt1") == 1500 * ms, "newest stamp");
  // carried on beyond the newest pose: 1 m/s along x and 1 rad/s about z go on
  {
    double ahead = 0;
    CHECK(s.Carried("nxt1", 1500 * ms + 25 * ms, 60 * ms, &m, &ahead), "no pose carried on for 25 ms");
    CHECK(std::fabs(m.t[0] - 0.525) < 1e-9 && std::fabs(m.t[1] - 2.0) < 1e-12 && std::fabs(ahead - 0.025) < 1e-12, "carried position %.6f after %.3f s", m.t[0], ahead);
    CHECK(std::fabs(m.R[0] - std::cos(0.525)) < 1e-9 && std::fabs(m.R[3] - std::sin(0.525)) < 1e-9, "carried rotation %.9f %.9f, should be %.9f %.9f", m.R[0], m.R[3], std::cos(0.525), std::sin(0.525));
    CHECK(!s.Carried("nxt1", 1500 * ms + 61 * ms, 60 * ms, &m), "a pose carried on beyond the limit");
    CHECK(!s.Carried("nxt1", 1500 * ms, 60 * ms, &m) && !s.Carried("nxt1", 1400 * ms, 60 * ms, &m), "a pose 'carried on' to a stamp that is not after the newest one");
    CHECK(!s.Carried("nxt9", 1500 * ms, 60 * ms, &m), "a pose carried on for a frame that was never heard");
  }
  // a pose that comes late goes to its place
  {
    const double pos[3] = {0.105, 2.0, 1.5};
    s.Add("nxt1", 1000 * ms + 105 * ms, pos, unit);
    CHECK(s.At("nxt1", 1000 * ms + 107 * ms, &m) && std::fabs(m.t[0] - 0.107) < 1e-9, "a late pose is not at its place: %.6f", m.t[0]);
  }
  // another drone: 30 poses per second, 3 m/s along y
  for (int i = 0; i <= 10; ++i) {
    const double t = i / 30.0, pos[3] = {4.0, 3 * t, 1.2};
    s.Add("nxt3", 1000 * ms + static_cast<int64_t>(t * 1e9), pos, unit);
  }
  const int64_t last = 1000 * ms + static_cast<int64_t>(10 / 30.0 * 1e9);
  CHECK(s.Place("nxt3", 1000 * ms + 50 * ms, p, &carried) && std::fabs(p[1] - 0.15) < 1e-6 && carried == 0, "a place between two poses: %.6f", p[1]);
  CHECK(s.Place("nxt3", last + 40 * ms, p, &carried) && std::fabs(p[1] - (1.0 + 0.12)) < 1e-6 && std::fabs(carried - 0.040) < 1e-9, "a place carried on for 40 ms: %.6f (%.3f s)", p[1], carried);
  CHECK(s.Place("nxt3", last + 200 * ms, p, &carried) && std::fabs(p[1] - (1.0 + 0.45)) < 1e-6, "a place is carried on for 150 ms at most: %.6f", p[1]);
  CHECK(!s.Place("nxt3", last + 301 * ms, p), "a place 0.3 s after the last pose");
  CHECK(!s.Place("nxt6", last, p), "a place of a drone that was never heard");
  // one pose only: the place itself, for a short time
  {
    const double pos[3] = {1, 1, 1};
    s.Add("nxt10", 2000 * ms, pos, unit);
    CHECK(s.Place("nxt10", 2000 * ms + 80 * ms, p) && p[0] == 1, "one pose alone");
    CHECK(s.Place("nxt10", 2000 * ms - 100 * ms, p) && p[0] == 1, "a stamp shortly before the only pose");
    CHECK(!s.Place("nxt10", 2000 * ms - 400 * ms, p), "a stamp long before the only pose");
  }
  // a gap in a drone's poses is not bridged
  {
    const double a[3] = {0, 0, 1}, b[3] = {5, 0, 1};
    s.Add("nxt7", 3000 * ms, a, unit);
    s.Add("nxt7", 3000 * ms + 33 * ms, a, unit);
    s.Add("nxt7", 4000 * ms, b, unit);
    CHECK(s.Place("nxt7", 3000 * ms + 100 * ms, p) && p[0] == 0, "inside a gap the last pose before it counts: %.3f", p[0]);
    CHECK(!s.Place("nxt7", 3000 * ms + 600 * ms, p), "0.6 s into a gap there is no place");
  }
  // a pose from the past (a stamp of zero, another source that is behind) is left out, as tf2 leaves it out: the poses around a cloud stay what they are
  {
    const double pos[3] = {9, 9, 9};
    CHECK(!s.Add("nxt1", 100 * ms, pos, unit) && !s.Add("nxt1", 0, pos, unit), "a pose from the past was taken");
    CHECK(s.Newest("nxt1") == 1500 * ms && s.At("nxt1", 1000 * ms + 123 * ms, &m) && std::fabs(m.t[0] - 0.123) < 1e-9, "a pose from the past changed the others: %.6f", m.t[0]);
    // ... but when nothing else comes any more, the clock was set back: the frame starts anew
    bool took = false;
    for (int i = 0; i < PoseStore::kAgain + 2; ++i) took = s.Add("nxt1", 200 * ms + i * ms, pos, unit);
    CHECK(took && s.Newest("nxt1") < 300 * ms && s.At("nxt1", s.Newest("nxt1"), &m) && m.t[0] == 9 && !s.At("nxt1", 1000 * ms + 123 * ms, &m), "after the clock was set back the frame does not start anew");
  }
  // poses are kept by their age, not by their number: 2,000 poses per second for 2 s, and the pose of a cloud that is 0.3 s old is there
  for (int i = 0; i < 4000; ++i) {
    const double pos[3] = {1e-3 * i, 0, 0};
    s.Add("nxt2", 5000 * ms + i * ms / 2, pos, unit);
  }
  CHECK(s.At("nxt2", 5000 * ms + 1700 * ms, &m) && std::fabs(m.t[0] - 3.4) < 1e-9, "at 2,000 poses per second the pose 0.3 s before the newest one is gone");
  CHECK(!s.At("nxt2", 5000 * ms + 100 * ms, &m), "poses older than the span are kept");
  // a quaternion that is not of length one is made one (tf2 does), one of length zero or a number that is none is not taken
  {
    const double pos[3] = {1, 2, 3}, q2[4] = {0, 0, 1.2 * std::sin(0.4), 1.2 * std::cos(0.4)}, zero[4] = {0, 0, 0, 0}, bad[3] = {NAN, 0, 0}, inf[3] = {INFINITY, 0, 0};
    CHECK(s.Add("nxt8", 6000 * ms, pos, q2) && s.At("nxt8", 6000 * ms, &m), "a quaternion of length 1.2 was not taken");
    CHECK(std::fabs(m.R[0] - std::cos(0.8)) < 1e-12 && std::fabs(m.R[3] - std::sin(0.8)) < 1e-12 && std::fabs(m.R[8] - 1) < 1e-12, "a quaternion of length 1.2 gives another rotation: %.9f %.9f", m.R[0], m.R[3]);
    CHECK(!s.Add("nxt8", 6010 * ms, pos, zero) && !s.Add("nxt8", 6010 * ms, bad, unit) && !s.Add("nxt8", 6010 * ms, inf, unit) && s.Newest("nxt8") == 6000 * ms, "a pose that is none was taken");
  }
  // two poses of one stamp, as tf2 has them: a stamp before goes towards the first, the stamp itself and later ones start from the second
  {
    const double p0[3] = {0, 0, 0}, p1[3] = {1, 0, 0}, p2[3] = {2, 0, 0}, p3[3] = {3, 0, 0};
    s.Add("nxt9", 7000 * ms, p0, unit);
    s.Add("nxt9", 7010 * ms, p1, unit);
    s.Add("nxt9", 7010 * ms, p2, unit);
    s.Add("nxt9", 7020 * ms, p3, unit);
    MapPose a, b, c;
    CHECK(s.At("nxt9", 7005 * ms, &a) && s.At("nxt9", 7010 * ms, &b) && s.At("nxt9", 7015 * ms, &c), "no pose around two poses of one stamp");
    CHECK(std::fabs(a.t[0] - 0.5) < 1e-12 && b.t[0] == 2 && std::fabs(c.t[0] - 2.5) < 1e-12, "two poses of one stamp: %.3f %.3f %.3f (tf2: 0.5 2 2.5)", a.t[0], b.t[0], c.t[0]);
  }
  // poses less than 5 ms apart are not carried on (their difference is noise)
  {
    const double p0[3] = {0, 0, 0}, p1[3] = {0.001, 0, 0};
    s.Add("nxt12", 8000 * ms, p0, unit);
    s.Add("nxt12", 8000 * ms + 2 * ms, p1, unit);
    CHECK(!s.Carried("nxt12", 8000 * ms + 20 * ms, 30 * ms, &m), "poses 2 ms apart were carried on");
  }
  CHECK(s.Frames().size() == 8, "%zu frames", s.Frames().size());   // nxt1, nxt2, nxt3, nxt7, nxt8, nxt9, nxt10, nxt12
  std::printf("pose_store_test: %d passed, %d failed\n", passed, failed);
  return failed != 0;
}
