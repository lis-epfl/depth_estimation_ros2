// At most so many image sets per second (node parameter max_rate). Which ones is decided by their stamps, before anything is decoded, so the used ones keep an
// even distance whatever the transport does. A camera rate divided by a whole number comes out: of 30 sets per second 15 are used with max_rate 15 (and with 25: 33 ms
// are too close for it), of 25 sets per second 12.5.
#pragma once
#include <atomic>
#include <cmath>
#include <cstdint>

namespace depth_estimation {

class RateLimit {
 public:
  // per_second: 0 = every set, or at least 2 (the node reports a second without a cloud as a fault). False: not such a number.
  bool Set(double per_second) {
    if (!(per_second >= 0) || !std::isfinite(per_second) || (per_second > 0 && per_second < 2)) return false;
    gap_ = per_second > 0 ? static_cast<int64_t>(1e9 / per_second) - kJitter : 0;
    return true;
  }
  // Is the set with this stamp [ns] worked on? One that is not newer than the last used one is: the clock was set back, or a recording began again.
  bool Wants(int64_t stamp) const {
    const int64_t last = last_;
    return gap_ <= 0 || last == kNone || stamp <= last || stamp - last >= gap_;
  }
  // The set is complete and goes on to the network
  void Used(int64_t stamp) { last_ = stamp; }
  // ... and gave no cloud (a damaged image, a failure): the next one is worked on at once
  void NoCloud(int64_t stamp) { last_.compare_exchange_strong(stamp, kNone); }

 private:
  static constexpr int64_t kJitter = 5000000, kNone = INT64_MIN;   // [ns] by which the stamps of the cameras may vary
  int64_t gap_ = 0;
  std::atomic<int64_t> last_{kNone};
};

}  // namespace depth_estimation
