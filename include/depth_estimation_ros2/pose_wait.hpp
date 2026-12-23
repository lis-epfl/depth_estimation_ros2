// Does a finished cloud go out, or is it held until the drone's pose for it has arrived (node parameter wait_for_pose)? The map builder looks up the pose at the stamp of the cloud
// and does not wait for it: when no pose with that stamp or a later one has arrived, it throws the cloud away. So a cloud is held until such a pose has been heard, for kLongest at
// most, and not at all where it would wait in vain: no pose was ever heard, the poses have stopped, or another clock makes their stamps. Stamps are compared with stamps only; how
// long a cloud has waited is told by a clock that nobody sets. Times in ns.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>

namespace depth_estimation {

class PoseWait {
 public:
  // The onboard odometry of a recorded flight (9 poses per second, 64 to 167 ms late) needs up to 184 ms when the cloud is finished 87 ms after its pictures
  static constexpr int64_t kLongest = 200000000;
  static constexpr int64_t kFar = 500000000;                                   // the newest pose is so much older than the cloud: the poses have stopped, or it is another clock
  enum class Poses { kUnknown, kThere, kNone, kOld, kAhead, kLate };           // what is to be said about them

  // A pose with this stamp has arrived at the time `at` (of a clock that nobody sets). An older stamp counts only when nothing newer has come for a second: then the clock was set back,
  // or a recording began again. Else a second source of the frame that is behind, or a stamp of zero, would make clouds wait whose pose is there
  void Heard(int64_t stamp, int64_t at) {
    if (stamp <= newest_ && at - heard_at_ < kBack) return;
    newest_ = stamp;
    heard_at_ = at;
  }
  // Has a cloud with this stamp to wait for its pose?
  bool Misses(int64_t stamp) const {
    const int64_t n = newest_;
    return n != kNever && n < stamp && stamp - n <= kFar;
  }
  // A cloud goes out (in_vain: at the end of the longest wait)
  Poses Judge(int64_t stamp, bool in_vain) {
    const int64_t n = newest_;
    if (n == kNever) return ++without_ > 20 ? Poses::kNone : Poses::kUnknown;  // (after the start it takes a moment until the first one is heard)
    late_ = std::min(20, std::max(0, late_ + (in_vain ? 1 : -1)));
    if (stamp - n > kFar) return Poses::kOld;
    if (n - stamp > 4 * kFar) return Poses::kAhead;
    return late_ >= 10 ? Poses::kLate : Poses::kThere;
  }
  // How far the newest pose is ahead of this stamp [s]
  double Ahead(int64_t stamp) const { return 1e-9 * static_cast<double>(newest_ - stamp); }

 private:
  static constexpr int64_t kNever = INT64_MIN, kBack = 1000000000;
  std::atomic<int64_t> newest_{kNever};                                        // written by the thread that hears the poses ...
  int64_t heard_at_ = 0;                                                       // ... which alone reads and writes this one; the rest belongs to the thread that sends the clouds
  int without_ = 0, late_ = 0;
};

}  // namespace depth_estimation
