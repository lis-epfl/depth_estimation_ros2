// Can the map builder take a cloud for every image set? It says so itself (node parameter max_rate_auto): it publishes a map when it is done with a cloud, so the time from a
// cloud (or from the map before, if that came later) to its map is the time it needs, the way there and back included. While every cloud gets its map and that time stays below
// the time between two image sets, every set becomes a cloud. Else, at the start and from the first doubts on, max_rate holds. It also holds when this node's own network needs
// too long for every set: then sets would wait for it, and the clouds would be more but older. A network that needs about as long as the cameras, or a little longer (f10: 35 ms,
// the cameras 33 or 40), may let a set wait for a short time; one that would wait longer is left out, by its stamp, before anything is decoded (SetsMayWait): 25 clouds from 30 sets
// per second, evenly spread, instead of 15. f10 keeps this pace of 5 sets in 6 although its weights of 2026-12-24 would allow 28 of 30: with 28 the map builder has 29 instead of 33 ms
// for a cloud, and beside two busy programs on the Orin NX the node then fell back to 15 where the steady pace held 25 (least_ms below). A map does not say which cloud it was made from:
//   at max_rate  it counts as the answer to the newest cloud. A second map before the next cloud, or none, begins the judgement anew, so a map builder with a timer of its own,
//                one that falls behind or one that misses poses does not pass. One that is always a whole cloud behind would: its map for the cloud before comes soon after the
//                newest one. So at the end of the judgement ONE CLOUD IS LEFT OUT. A map that comes in this gap was owed from before: the judgement begins anew;
//   every set    it counts as the answer to the OLDEST cloud without one: after a cloud that got no map all later ones look late, and max_rate is back within a few clouds.
// And it has to be allowed: a map builder with the fault that can end it in flight gets no more clouds than max_rate, however fast it is (Allow).
// Times in ns, of a clock that nobody sets.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <mutex>

namespace depth_estimation {

class MapPace {
 public:
  // The most time per cloud, as a share of the time between two image sets: to begin with every set, and to stay there (30 sets per second: 28 and 32 ms)
  static constexpr double kBegin = 0.85, kStay = 0.95;
  enum class Why { kNoMaps, kSlow, kNotEach, kNetwork };                       // what speaks against every set
  struct State {
    bool every = false;
    Why why = Why::kNoMaps;
    double cloud_ms = 0, period_ms = 0, work_ms = 0;                           // what the map builder needs per cloud (the last ones), from one image set to the next, and what the network needs per set
    double most_ms = 0;                                                        // the most that the network may need for that
    double gap_ms = 0;                                                         // the least time between two clouds at this pace: the map builder has to be done in it
  };
  static constexpr double kNetwork = 1.3;                                      // ... if sets may wait for it, as a share of period_ms: 43 ms at 30 sets per second (it does 3 of 4 then)

  // For a network that needs about as long for a set as the cameras, or a little longer: a set may wait for it, but no longer than this share of the time between two image
  // sets (before the first set). 0: every set or max_rate, nothing between
  // least_ms: the pace is that of a network that needs at least so long for a set, also when it is faster (0: as fast as it is)
  void SetsMayWait(double share, double least_ms = 0) {
    std::lock_guard<std::mutex> lock(mutex_);
    may_wait_ = share;
    least_ms_ = least_ms;
  }
  // An image set is complete
  void Set(int64_t stamp) {
    std::lock_guard<std::mutex> lock(mutex_);
    const double ms = 1e-6 * static_cast<double>(stamp - last_set_), p = now_.period_ms;
    last_set_ = stamp;
    if (ms > 5 && ms < 500) now_.period_ms = p == 0 ? ms : p + (ms < p && may_wait_ == 0 ? 0.3 : 0.03) * (std::min(ms, 1.5 * p) - p);   // (a lost set is no slower camera. Where sets may wait: the mean, stamps of an older camera driver are uneven)
  }
  // Does the set with this stamp become a cloud now (t), whatever max_rate says? While a map is late: only what max_rate allows
  bool Takes(int64_t t, int64_t stamp) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!now_.every || !(open_.empty() || Busy(t) <= kStay * Apart())) return false;
    const double wait = 1e-6 * static_cast<double>(free_ - stamp);             // [ms] that it would wait for the network
    return may_wait_ == 0 || wait <= may_wait_ * now_.period_ms || wait > 500;   // (so long: the clock of the cameras was set back)
  }
  // The set is complete and goes on to the network. (By the stamps: what the transport adds is the same for all sets, and a late one does not count twice)
  void Used(int64_t stamp) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (free_ < stamp || free_ - stamp > 500000000) free_ = stamp;
    free_ += static_cast<int64_t>(1e6 * (std::max(now_.work_ms, least_ms_) + kBetween));
  }
  // May every set become a cloud at all? The fault of the map builder comes with the clouds: only when it says that it is cured (depth_estimation.cpp, Listen)
  void Allow() {
    std::lock_guard<std::mutex> lock(mutex_);
    allowed_ = true;
  }
  // max_rate would take the set that is complete now. Is it left out all the same? (Once, before every set becomes a cloud: above)
  bool LeaveOut() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (gap_ != Gap::kDue) return false;
    gap_ = Gap::kOpen;
    return true;
  }
  // A cloud goes out; the network has worked on its set for so long
  void Sent(int64_t t, double work_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    now_.work_ms += (now_.work_ms == 0 ? 1.0 : 0.1) * (work_ms - now_.work_ms);
    if ((now_.every ? open_.size() >= 3 : !open_.empty()) || !NetworkKeepsUp()) Doubt(Why::kNotEach, t);
    if (gap_ == Gap::kOpen) {                                                  // the gap is over, and no map has come in it that was not expected
      gap_ = Gap::kNone;
      now_.every = true;
      since_ = t;
      late_ = 0;
    }
    if (!now_.every) open_.clear();
    open_.push_back(t);
  }
  // A map has arrived
  void Map(int64_t t) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (open_.empty()) {
      if (!now_.every || (late_ += 4) >= 12) Doubt(Why::kNotEach, t);
      return;
    }
    const double ms = Busy(t);
    const bool late = ms > (now_.every ? kStay : kBegin) * Apart();
    now_.cloud_ms += (now_.cloud_ms == 0 ? 1.0 : 0.2) * (ms - now_.cloud_ms);
    last_map_ = t;
    open_.pop_front();
    if (now_.every) {
      late_ = late ? late_ + 4 : std::max(0, late_ - 1);
      if (late_ >= 12) Doubt(Why::kSlow, t);                                   // three late ones in a row, four of eight, ...
      return;
    }
    if (answers_++ == 0) since_ = t;
    late_ += late;
    if (10 * late_ > std::max(answers_, 20)) return Doubt(Why::kSlow, t);      // (more than one in ten: begin anew at once, so that no slow phase is part of the next judgement)
    if (allowed_ && gap_ == Gap::kNone && t - since_ >= wait_ && answers_ >= 20) gap_ = Gap::kDue;
  }
  // There is no map builder to listen to, or another one
  void Nobody() {
    std::lock_guard<std::mutex> lock(mutex_);
    now_ = State{false, Why::kNoMaps, 0, now_.period_ms, now_.work_ms};
    open_.clear();
    answers_ = late_ = 0;
    gap_ = Gap::kNone;
    wait_ = kWait;
    allowed_ = false;
  }
  State Now() const {
    std::lock_guard<std::mutex> lock(mutex_);
    State s = now_;
    s.most_ms = Most();
    s.gap_ms = Apart();
    return s;
  }

 private:
  static constexpr int64_t kWait = 2000000000;                                 // so long everything has to be right before every set becomes a cloud ...
  static constexpr double kBetween = 1;                                        // [ms] from the end of one set in the network to the begin of the next, and a little room
  double Busy(int64_t t) const { return 1e-6 * static_cast<double>(t - std::max(open_.front(), last_map_)); }   // [ms] for the oldest cloud without a map
  double Apart() const { return may_wait_ > 0 ? std::max({now_.period_ms, now_.work_ms, least_ms_}) : now_.period_ms; }
  double Most() const { return (may_wait_ > 0 ? kNetwork : kStay) * now_.period_ms; }
  bool NetworkKeepsUp() const { return now_.period_ms == 0 || now_.work_ms <= Most(); }
  void Doubt(Why why, int64_t t) {
    if (now_.every || gap_ == Gap::kOpen) wait_ = now_.every && t - since_ > 5 * kWait ? kWait : std::min(2 * wait_, 30 * kWait);   // ... and twice as long after each try that did not last 10 s, up to a minute
    now_.every = false;
    gap_ = Gap::kNone;
    now_.why = NetworkKeepsUp() ? why : Why::kNetwork;
    answers_ = late_ = 0;
  }
  enum class Gap { kNone, kDue, kOpen };                                       // the cloud that is left out at the end of the judgement
  mutable std::mutex mutex_;
  State now_;
  bool allowed_ = false;
  Gap gap_ = Gap::kNone;
  std::deque<int64_t> open_;                                                   // when the clouds without a map went out
  int64_t last_set_ = 0, last_map_ = 0, since_ = 0, wait_ = kWait;             // since_: begin of the judgement, or of every set
  double may_wait_ = 0, least_ms_ = 0;                                         // SetsMayWait
  int64_t free_ = 0;                                                           // when the network is done with the sets that it has got, in the time of the stamps
  int answers_ = 0, late_ = 0;
};

}  // namespace depth_estimation
