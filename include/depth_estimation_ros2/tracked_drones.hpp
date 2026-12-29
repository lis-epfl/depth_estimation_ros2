// Which of the other drones the map builder cuts out of a cloud, decided as the map builder decides it (multi_agent_pkgs, mapping_util/src/map_builder.cpp of 2026-12-23:
// TrackedCallback and CutDrone).
//
// A drone whose frame is one of the map builder's gated_frames is placed through relative localisation only. While that is not locked on, its pose on /tf is not to be trusted, and
// the map builder leaves its points in the cloud: the drone stands in the map as an obstacle then. The lock is announced on the map builder's tracked_topic (std_msgs/String, ten
// times a second in the fleet): the frames that are tracked now, separated by blanks; "<frame>!" = that drone's transform has just jumped, it starts anew.
//
// The depth node keeps the same list, because a reading in a drone's zone cannot mark an obstacle any more (map_cloud.hpp): a drone that the map builder would leave in the cloud
// must not be taken out here. A frame that is not gated is always cut out, as in the map builder.
#ifndef DEPTH_ESTIMATION_ROS2_TRACKED_DRONES_HPP_
#define DEPTH_ESTIMATION_ROS2_TRACKED_DRONES_HPP_

#include <algorithm>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace depth_estimation {

class TrackedDrones {
 public:
  // gated: the frames that are cut out only while they are tracked. timeout: a list older than this counts for nothing [s]
  void Set(const std::vector<std::string>& gated, double timeout_s) {
    std::lock_guard<std::mutex> lock(mutex_);
    gated_ = gated;
    timeout_ = timeout_s;
  }

  // A list has come. now: the clock of the clouds' stamps [s]
  void Heard(const std::string& list, double now) {
    std::map<std::string, double> since;
    std::istringstream in(list);
    std::string frame;
    std::lock_guard<std::mutex> lock(mutex_);
    const bool fresh = now - heard_ <= timeout_;                               // (after a gap every frame starts anew)
    while (in >> frame) {
      const bool jumped = !frame.empty() && frame.back() == '!';
      if (jumped) frame.pop_back();
      const auto it = since_.find(frame);
      since[frame] = fresh && !jumped && it != since_.end() ? it->second : now;
    }
    since_.swap(since);
    heard_ = now;
  }

  // Is this drone cut out of a cloud with this stamp?
  bool Cut(const std::string& frame, double cloud_stamp, double now) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (std::find(gated_.begin(), gated_.end(), frame) == gated_.end()) return true;   // a drone in this one's frame: always
    if (now - heard_ > timeout_) return false;
    const auto it = since_.find(frame);
    return it != since_.end() && cloud_stamp >= it->second;
  }

  bool Gated(const std::string& frame) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::find(gated_.begin(), gated_.end(), frame) != gated_.end();
  }
  size_t Count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return gated_.size();
  }

 private:
  mutable std::mutex mutex_;
  std::vector<std::string> gated_;
  double timeout_ = 0.5;
  std::map<std::string, double> since_;  // per tracked frame: since when
  double heard_ = -1e18;                 // the last list
};

}  // namespace depth_estimation

#endif  // DEPTH_ESTIMATION_ROS2_TRACKED_DRONES_HPP_
