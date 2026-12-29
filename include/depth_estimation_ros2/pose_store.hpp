// The poses heard on /tf, kept per frame for the cloud of the map's voxels (map_cloud.hpp):
//   Add()    takes what tf2 takes, as tf2 takes it (checked against tf2 of ROS 2 Humble): a quaternion of any length is made one of length one; a pose more than a second older than
//            the newest one is left out (tf2: "data from the past"); two poses of one stamp are both kept
//   At()     the pose of the cloud's own frame at a cloud's stamp, between the two poses around it: what tf2 gives the map builder for the same stamp (translation linear, rotation slerp)
//   Carried() the same frame's pose a little AFTER its newest pose, carried on from the last two (the turn between them goes on at its rate): for a cloud whose pose is late. The drone's
//            own pose comes 10 ms after its stamp as a rule, but 1 in 100 took 55 to 66 ms in the four-drone flight of 18 December 2026
//   Place()  where another drone is at that stamp: between two poses when one with the stamp or a later one has come; else carried on from the last two in a straight line. A drone's
//            pose reaches this computer 25 ms after its stamp (95 %: 55 ms; four-drone flight of 18 December 2026, 30 poses per second) and the cloud of the fast networks is ready
//            after 46 ms, so the pose for the cloud's stamp is often not there yet; a map builder that looks it up at that moment leaves the drone's points in the cloud.
// Only direct poses of the map's frame are kept (parent = the map's frame); times in ns. All calls may come from different threads.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "depth_estimation_ros2/map_cloud.hpp"

namespace depth_estimation {

class PoseStore {
 public:
  static constexpr size_t kKeep = 8192;                    // poses per frame at most ...
  static constexpr int64_t kSpan = 1500000000;             // ... and none older than the newest one by more than this (the cloud's pose is asked for 0.1 to 0.3 s after its stamp)
  static constexpr int kAgain = 50;                        // so many poses from the past in a row: the clock was set back or a recording began again, the frame starts anew
  static constexpr int64_t kAhead = 150000000;             // a place is carried on for this long at most
  static constexpr int64_t kOld = 300000000;               // and not used at all when the newest pose is older than this
  static constexpr int64_t kBack = 1000000000;             // a pose older than the newest by more than this is "from the past"

  // p: x y z, q: x y z w. false: not taken (a number that is none, a quaternion of length zero, or a pose from the past)
  bool Add(const std::string& frame, int64_t stamp, const double* p, const double* q) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!(n > 1e-9) || !std::isfinite(n) || !std::isfinite(p[0] + p[1] + p[2])) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    std::deque<Pose>& d = poses_[frame];
    if (!d.empty() && stamp < d.back().stamp - kBack) {
      if (++past_[frame] < kAgain) return false;           // a straggler (another source that is behind, a stamp of zero): tf2 does not take it either
      d.clear();
    }
    past_[frame] = 0;
    Pose e;
    e.stamp = stamp;
    for (int a = 0; a < 3; ++a) e.p[a] = p[a];
    for (int a = 0; a < 4; ++a) e.q[a] = q[a] / n;
    d.insert(std::upper_bound(d.begin(), d.end(), stamp, [](int64_t s, const Pose& x) { return s < x.stamp; }), e);   // (behind a pose of the same stamp: tf2 keeps both)
    while (d.size() > kKeep || d.back().stamp - d.front().stamp > kSpan) d.pop_front();
    return true;
  }

  // The newest stamp of a frame; INT64_MIN: none
  int64_t Newest(const std::string& frame) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = poses_.find(frame);
    return it == poses_.end() || it->second.empty() ? INT64_MIN : it->second.back().stamp;
  }

  // The frame's pose at the stamp. false: no pose at or after the stamp has come yet, or none at or before it
  bool At(const std::string& frame, int64_t stamp, MapPose* out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = poses_.find(frame);
    if (it == poses_.end()) return false;
    const std::deque<Pose>& d = it->second;
    auto hi = std::lower_bound(d.begin(), d.end(), stamp, [](const Pose& x, int64_t s) { return x.stamp < s; });
    if (hi == d.end()) return false;
    if (hi->stamp == stamp) {
      while (hi + 1 != d.end() && (hi + 1)->stamp == stamp) ++hi;   // (two poses of this very stamp: tf2 answers with the later one; a stamp before them goes towards the first)
      Fill(hi->p, hi->q, out);
      return true;
    }
    if (hi == d.begin()) return false;
    const Pose& a = *(hi - 1);
    const Pose& b = *hi;
    const double r = static_cast<double>(stamp - a.stamp) / static_cast<double>(b.stamp - a.stamp);
    double p[3], q[4];
    for (int k = 0; k < 3; ++k) p[k] = a.p[k] + r * (b.p[k] - a.p[k]);
    Slerp(a.q, b.q, r, q);
    Fill(p, q, out);
    return true;
  }

  // The frame's pose at a stamp up to `most` after its newest pose, carried on from its last two poses. false: the stamp is not after the newest pose or too far after it, there are
  // no two poses, or the two are more than 50 ms apart. ahead (unless null): how far it was carried [s]
  bool Carried(const std::string& frame, int64_t stamp, int64_t most, MapPose* out, double* ahead = nullptr) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = poses_.find(frame);
    if (it == poses_.end() || it->second.size() < 2) return false;
    const Pose& b = it->second.back();
    const Pose& a = *(it->second.end() - 2);
    const int64_t gap = b.stamp - a.stamp, dt = stamp - b.stamp;
    if (dt <= 0 || dt > most || gap < 5000000 || gap > 50000000) return false;   // (poses less than 5 ms apart: their difference is noise, carried on thirty times)
    const double r = static_cast<double>(dt) / static_cast<double>(gap);
    double p[3], q[4];
    for (int k = 0; k < 3; ++k) p[k] = b.p[k] + r * (b.p[k] - a.p[k]);
    // the turn from a to b: d = conj(a) b; the pose after b: b d^r
    double an = 0, bn = 0;
    for (int k = 0; k < 4; ++k) { an += a.q[k] * a.q[k]; bn += b.q[k] * b.q[k]; }
    an = std::sqrt(an);
    bn = std::sqrt(bn);
    const double ax = -a.q[0] / an, ay = -a.q[1] / an, az = -a.q[2] / an, aw = a.q[3] / an, bx = b.q[0] / bn, by = b.q[1] / bn, bz = b.q[2] / bn, bw = b.q[3] / bn;
    double d[4] = {aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz};
    if (d[3] < 0)
      for (double& x : d) x = -x;
    const double sn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), th = 2 * std::atan2(sn, d[3]) * r;
    double e[4] = {0, 0, 0, 1};
    if (sn > 1e-12) {
      const double k = std::sin(th / 2) / sn;
      e[0] = d[0] * k; e[1] = d[1] * k; e[2] = d[2] * k; e[3] = std::cos(th / 2);
    }
    q[0] = bw * e[0] + bx * e[3] + by * e[2] - bz * e[1];
    q[1] = bw * e[1] - bx * e[2] + by * e[3] + bz * e[0];
    q[2] = bw * e[2] + bx * e[1] - by * e[0] + bz * e[3];
    q[3] = bw * e[3] - bx * e[0] - by * e[1] - bz * e[2];
    Fill(p, q, out);
    if (ahead) *ahead = 1e-9 * static_cast<double>(dt);
    return true;
  }

  // Where the frame's origin is at the stamp (see above). carried (unless null): how far the place was carried beyond the newest pose [s], 0 between two poses
  bool Place(const std::string& frame, int64_t stamp, double* p, double* carried = nullptr) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = poses_.find(frame);
    if (it == poses_.end() || it->second.empty()) return false;
    const std::deque<Pose>& d = it->second;
    if (carried) *carried = 0;
    const auto hi = std::lower_bound(d.begin(), d.end(), stamp, [](const Pose& x, int64_t s) { return x.stamp < s; });
    if (hi != d.end()) {
      if (hi == d.begin()) {
        if (hi->stamp - stamp > kOld) return false;                           // (all poses are newer than the cloud by more than that: another clock)
        for (int k = 0; k < 3; ++k) p[k] = hi->p[k];
        return true;
      }
      const Pose& a = *(hi - 1);
      const Pose& b = *hi;
      if (b.stamp - a.stamp > kOld) return stamp - a.stamp <= 0 ? false : Carry(d, hi - 1, stamp, p, carried);   // (a gap in the poses: not across it)
      const double r = static_cast<double>(stamp - a.stamp) / static_cast<double>(b.stamp - a.stamp);
      for (int k = 0; k < 3; ++k) p[k] = a.p[k] + r * (b.p[k] - a.p[k]);
      return true;
    }
    return Carry(d, d.end() - 1, stamp, p, carried);
  }

  // The frames that have poses
  std::vector<std::string> Frames() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> f;
    for (const auto& e : poses_)
      if (!e.second.empty()) f.push_back(e.first);
    return f;
  }

 private:
  struct Pose {
    int64_t stamp;
    double p[3], q[4];
  };
  // from the pose at `last` on, in a straight line with the speed between it and the pose before
  static bool Carry(const std::deque<Pose>& d, std::deque<Pose>::const_iterator last, int64_t stamp, double* p, double* carried) {
    const int64_t dt = stamp - last->stamp;
    if (dt > kOld) return false;
    const int64_t step = std::min(dt, kAhead);
    double v[3] = {0, 0, 0};
    if (last != d.begin()) {
      const Pose& b = *(last - 1);
      const int64_t gap = last->stamp - b.stamp;
      if (gap >= 5000000 && gap <= kOld)
        for (int k = 0; k < 3; ++k) v[k] = (last->p[k] - b.p[k]) / static_cast<double>(gap);
    }
    for (int k = 0; k < 3; ++k) p[k] = last->p[k] + v[k] * static_cast<double>(step);
    if (carried) *carried = 1e-9 * static_cast<double>(dt);
    return true;
  }
  static void Slerp(const double* a, const double* b0, double r, double* q) {
    double b[4] = {b0[0], b0[1], b0[2], b0[3]}, dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (dot < 0) {
      dot = -dot;
      for (double& x : b) x = -x;
    }
    double wa = 1 - r, wb = r;
    if (dot < 0.9999999) {
      const double th = std::acos(std::min(1.0, dot)), s = std::sin(th);
      wa = std::sin((1 - r) * th) / s;
      wb = std::sin(r * th) / s;
    }
    double n = 0;
    for (int k = 0; k < 4; ++k) {
      q[k] = wa * a[k] + wb * b[k];
      n += q[k] * q[k];
    }
    n = std::sqrt(n);
    for (int k = 0; k < 4; ++k) q[k] /= n;
  }
  static void Fill(const double* p, const double* q0, MapPose* out) {
    double q[4], n = std::sqrt(q0[0] * q0[0] + q0[1] * q0[1] + q0[2] * q0[2] + q0[3] * q0[3]);
    for (int k = 0; k < 4; ++k) q[k] = q0[k] / n;
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double R[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                         2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)};
    for (int k = 0; k < 9; ++k) out->R[k] = R[k];
    for (int k = 0; k < 3; ++k) out->t[k] = p[k];
  }

  mutable std::mutex mutex_;
  std::map<std::string, std::deque<Pose>> poses_;
  std::map<std::string, int> past_;      // per frame: poses from the past in a row
};

}  // namespace depth_estimation
