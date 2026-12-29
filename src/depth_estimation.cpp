#include "depth_estimation_ros2/depth_estimation.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <optional>
#include <utility>

namespace depth_estimation {
namespace {

using Clock = std::chrono::steady_clock;
double MsSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
int64_t SteadyNs() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(); }
struct Busy {   // `since` tells for how long the work of this block has been going on
  explicit Busy(std::atomic<int64_t>& s) : since(s) { since = SteadyNs(); }
  ~Busy() { since = 0; }
  std::atomic<int64_t>& since;
};

// The clock of the throttled messages. With the node's ROS clock they would all stay away after that clock was set back (time synchronisation, a recording
// played again), until it has passed the time of the last message
rclcpp::Clock& Steady() {
  static rclcpp::Clock clock(RCL_STEADY_TIME);
  return clock;
}

int64_t Ns(const builtin_interfaces::msg::Time& t) { return static_cast<int64_t>(t.sec) * 1000000000LL + t.nanosec; }

constexpr char kMapType[] = "env_builder_msgs/msg/VoxelGridStamped";   // the maps of the fleet's map builder

// Do two ends of topics belong to one node? Where drones see each other's topics a name may be there twice; the first 12 bytes of an address stand for the program
bool SameNode(const rclcpp::TopicEndpointInfo& a, const rclcpp::TopicEndpointInfo& b) {
  return a.node_name() == b.node_name() && a.node_namespace() == b.node_namespace() && std::equal(a.endpoint_gid().begin(), a.endpoint_gid().begin() + 12, b.endpoint_gid().begin());
}

// Finds, for the message that just arrived on one camera, its partners on the other three (same stamp, or the nearest within
// slop_ns). On success fills pick and drops everything up to the picked stamps from the waiting lists.
template <typename Ptr>
bool Match(std::array<std::deque<Ptr>, 4>& wait, int64_t stamp, int64_t slop_ns, std::array<Ptr, 4>* pick) {
  std::array<size_t, 4> at{};
  for (int k = 0; k < 4; ++k) {
    int64_t best = -1;
    for (size_t i = 0; i < wait[k].size(); ++i) {
      const int64_t d = std::llabs(Ns(wait[k][i]->header.stamp) - stamp);
      if (d <= slop_ns && (best < 0 || d < best)) {
        best = d;
        at[k] = i;
      }
    }
    if (best < 0) return false;
  }
  for (int k = 0; k < 4; ++k) {
    (*pick)[k] = wait[k][at[k]];
    wait[k].erase(wait[k].begin(), wait[k].begin() + at[k] + 1);
  }
  return true;
}

void FillCloud(sensor_msgs::msg::PointCloud2& msg, const builtin_interfaces::msg::Time& stamp, const std::string& frame, size_t n) {
  msg.header.stamp = stamp;
  msg.header.frame_id = frame;
  msg.height = 1;
  msg.width = static_cast<uint32_t>(n);
  msg.is_bigendian = false;
  msg.is_dense = true;
  msg.point_step = 12;
  msg.row_step = static_cast<uint32_t>(12 * n);
  msg.fields.resize(3);
  const char* names[3] = {"x", "y", "z"};
  for (int i = 0; i < 3; ++i) {
    msg.fields[i].name = names[i];
    msg.fields[i].offset = 4 * i;
    msg.fields[i].datatype = sensor_msgs::msg::PointField::FLOAT32;
    msg.fields[i].count = 1;
  }
  msg.data.resize(12 * n);
}

}  // namespace

DepthEstimation::DepthEstimation(const rclcpp::NodeOptions& options) : Node("depth_estimation_node", options) {
  DeclareParameters();
  // A name in a parameter file that this node does not know (a typing error, or a parameter of an older version) would be left out without a word
  for (const auto& p : get_node_parameters_interface()->get_parameter_overrides())
    if (!has_parameter(p.first) && p.first.rfind("qos_overrides.", 0) != 0) RCLCPP_WARN(get_logger(), "UNKNOWN PARAMETER %s: this node has none of this name, the setting has NO EFFECT", p.first.c_str());
  // All parameters are read once, at the start. Without this 'ros2 param set' answers "successful" and changes nothing, and 'ros2 param get' then shows a value that does not fly
  on_set_ = add_on_set_parameters_callback([this](const std::vector<rclcpp::Parameter>& all) {
    rcl_interfaces::msg::SetParametersResult r;
    r.successful = true;
    for (const rclcpp::Parameter& p : all) {
      if (p.get_name() == "use_sim_time" || p.get_name().rfind("qos_overrides.", 0) == 0) continue;
      r.successful = false;
      r.reason = "the parameters of this node are read at the start only: nothing has been changed. Set " + p.get_name() + " in the parameter file or the launch command and start the node again";
    }
    if (!r.successful) RCLCPP_WARN(get_logger(), "%s", r.reason.c_str());
    return r;
  });
  Load();
  // A network that gives every value a probability says itself where an uncertain ray may end (sure_or_safe.hpp), in place of the rule by the surfaces around
  cloud_opt_.sure_rule = cloud_opt_.safe_fill_radius > 0 && pipe_->Probabilities();
  cloud_opt_.sure.near_range = cloud_opt_.rule.near_range;
  if (pipe_->Probabilities()) {                                                // its trust is one from kSure on, below that it says where the ray may end
    const float asked = cloud_opt_.trust_min;
    cloud_opt_.trust_min = cloud_opt_.sure_rule ? kSure : std::max(asked, kSure);
    if (cloud_opt_.trust_min != asked) RCLCPP_INFO(get_logger(), "trust_min %.2f is not used: network f10 calls a reading trusted from %.2f on", asked, cloud_opt_.trust_min);
  } else if (f10_) {                                                           // f8 has taken over, with the settings of f9: settings that f10 does not use count again
    if (std::fabs(cloud_opt_.sparse_cell - 0.14f) < 1e-4f) cloud_opt_.sparse_cell = 0.1f;
    if (cloud_opt_.safe_fill_radius > 0 && cloud_opt_.own_rule && !(cloud_opt_.rule.near_trust <= 0.15f))
      RCLCPP_WARN(get_logger(), "NOT FOR FLIGHTS: safe_near_trust is more than 0.15 (default 0.1), and network f8, which runs in place of f10, uses it: uncertain readings close to the drone give no "
                  "point, and the map loses parts of near obstacles (docs/how_it_works.md)");
  }
  if (publish_combined_) pub_combined_ = create_publisher<sensor_msgs::msg::PointCloud2>(combined_topic_, rclcpp::QoS(2));
  if (publish_cameras_) {
    for (int k = 0; k < 4; ++k)
      pub_camera_[k] = create_publisher<sensor_msgs::msg::PointCloud2>(camera_topic_prefix_ + std::to_string(k), rclcpp::QoS(2));
  }
  if (debug_grid_) pub_debug_ = create_publisher<sensor_msgs::msg::CompressedImage>("/depth/debug_grid/compressed", rclcpp::QoS(2));
  if (cloud_opt_.safe_fill_radius > 0) pub_safe_ = create_publisher<sensor_msgs::msg::PointCloud2>("/depth/pointcloud/safe_points", rclcpp::QoS(2));
  listen_ = listen_ && pub_combined_ && max_rate_ > 0 && could_ > max_rate_;                  // (else there is nothing to gain)
  wait_for_pose_ = wait_for_pose_ && pub_combined_;
  if (map_cloud_ && !(pub_combined_ && cloud_opt_.sparse_cell > 0.f && (cloud_opt_.sure_rule || cloud_opt_.own_rule))) {
    RCLCPP_WARN(get_logger(), "map_cloud is not used: it sorts the points that only end rays (safe_cloud with network f10 or f9, safe_sparse_cell above 0), and this cloud has none");
    map_cloud_ = false;
  }
  if (calib_watch_ || pub_combined_) pub_diagnostics_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", rclcpp::QoS(10));
  srv_info_ = create_service<depth_estimation_ros2::srv::GetCameraInfo>(
      "~/get_camera_info", std::bind(&DepthEstimation::OnCameraInfo, this, std::placeholders::_1, std::placeholders::_2));
  decoders_ = std::make_unique<Workers>(8);
  builders_ = std::make_unique<Workers>(3);
  try {
    prep_thread_ = std::thread(&DepthEstimation::PrepLoop, this);
    gpu_thread_ = std::thread(&DepthEstimation::GpuLoop, this);
    pub_thread_ = std::thread(&DepthEstimation::PublishLoop, this);
    if (calib_watch_) alarm_thread_ = std::thread(&DepthEstimation::AlarmLoop, this);
    Subscribe();
    if (wait_for_pose_ || map_cloud_) {
      rclcpp::SubscriptionOptions o;
      o.callback_group = pose_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false);
      sub_poses_ = create_subscription<tf2_msgs::msg::TFMessage>("/tf", rclcpp::QoS(100), [](tf2_msgs::msg::TFMessage::ConstSharedPtr) {}, o);   // (as the map builder's own listener)
      pose_thread_ = std::thread(&DepthEstimation::PoseLoop, this);
      if (wait_for_pose_)
        RCLCPP_INFO(get_logger(), "wait_for_pose: a finished cloud goes out when a pose of '%s' with its stamp or a later one has come on /tf, after %.0f ms at the latest (README \"Before you fly\")",
                    frame_id_.c_str(), 1e-6 * PoseWait::kLongest);
      if (map_cloud_) {
        std::string others = drones_ask_ ? "those that the map builder cuts out; it is asked, and until it has answered none" : drones_auto_ ? "every frame '" + drone_stem_ + "<number>' on /tf" : drone_frames_.empty() ? "none" : "";
        for (const std::string& f : drone_frames_) others += (others.empty() ? "'" : ", '") + f + "'";
        RCLCPP_INFO(get_logger(), "map_cloud: with the pose of '%s' in '%s' (/tf) the cloud is sorted into the map's voxels of %.2f m: a voxel with %d or more readings keeps them, any other voxel that "
                    "holds something gets one point, which ends the map's rays and marks nothing. Other drones (%s): readings within %.2f m of the line of sight through their place and "
                    "%.2f m + %.2f d^2 along it only end rays (docs/map_cloud.md)", frame_id_.c_str(), map_frame_.c_str(), map_opt_.voxel, map_opt_.min_points, others.c_str(), map_opt_.zone_side,
                    map_opt_.zone_along, map_opt_.zone_d2);
        if (map_opt_.min_points < 2)
          RCLCPP_WARN(get_logger(), "map_cloud: map_min_points is 1: a map that takes ONE point in a voxel for an obstacle marks every point that shall only end its rays, and no sorting helps");
        if (frame_id_ == map_frame_)
          RCLCPP_INFO(get_logger(), "map_cloud: the cloud's frame is the map's frame ('%s'): the cloud is sorted as it is, no pose is looked for, and no other drone is taken out here (where this "
                      "drone stands is not known)", map_frame_.c_str());
      }
    }
    report_timer_ = create_wall_timer(std::chrono::seconds(5), std::bind(&DepthEstimation::Report, this));
    start_at_ = SteadyNs();
    watch_timer_ = create_wall_timer(std::chrono::milliseconds(250), std::bind(&DepthEstimation::Watch, this));
    if (pub_combined_) {
      try {
        fleet_ = rclcpp::get_typesupport_library(kMapType, "rosidl_typesupport_cpp") != nullptr;
      } catch (const std::exception&) {                                                        // (not installed here: another map builder than that of the fleet is used, or none)
      }
      listen_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
      if (map_cloud_ && !tracked_topic_.empty()) ListenTracked(tracked_topic_);            // (a topic set by hand; the map builder's own one is heard once it has said it)
      maps_timer_ = create_wall_timer(std::chrono::milliseconds(250), std::bind(&DepthEstimation::WatchMaps, this), listen_group_);
      listen_timer_ = create_wall_timer(std::chrono::seconds(1), [this] {
        try {
          Listen();
        } catch (const std::exception& e) {                                                    // the package with the type of the maps is not installed here (or the node is ending)
          RCLCPP_WARN_THROTTLE(get_logger(), Steady(), 60000, "The maps of %s cannot be read here: %s. So nobody notices when they stay away, and max_rate_auto has no effect", map_builder_.c_str(), e.what());
        }
      }, listen_group_);
    }
  } catch (...) {   // a topic name with a forbidden sign, Ctrl-C at this moment, no more threads: with threads still waiting the node would hang here for ever, without a word
    End();
    throw;
  }
  SayRate();
  RCLCPP_INFO(get_logger(), "Ready: points in frame '%s' on %s (trust >= %.2f, range %.2f-%.1f m, every %d. pixel)", frame_id_.c_str(),
              combined_topic_.c_str(), cloud_opt_.trust_min, cloud_opt_.range_min, cloud_opt_.range_max, cloud_opt_.stride);
  if (cloud_opt_.sure_rule)
    RCLCPP_INFO(get_logger(), "Safe cloud: a pixel below that trust ends its ray at the nearest surface up to which the network calls it free with %.0f %%, as a thinned point (one per %.2f m); "
                "uncertain readings inside %.1f m that %d of their 24 neighbours confirm mark an obstacle", 100 * (1 - safe_share_), cloud_opt_.sparse_cell, cloud_opt_.sure.near_range, cloud_opt_.sure.support);
  if (cloud_opt_.safe_fill_radius > 0 && !cloud_opt_.sure_rule)
    RCLCPP_INFO(get_logger(), "Safe cloud: pixels below that trust give a point at the nearest continuation of the trusted surfaces within %d window pixels (%.1f deg)",
                cloud_opt_.safe_fill_radius, cloud_opt_.safe_fill_radius / 2.2);
  if (cloud_opt_.safe_fill_radius > 0 && cloud_opt_.own_rule && !cloud_opt_.sure_rule)
    RCLCPP_INFO(get_logger(), "Safe cloud: own reading or safe value by what lies around the pixel; own readings inside %.1f m give a point from trust %.2f (no surface around) / %.2f (nearer than the surfaces around) on, "
                "thinned to one per %.2f m",
                cloud_opt_.rule.near_range, cloud_opt_.rule.near_trust, cloud_opt_.rule.near_trust_filled, cloud_opt_.sparse_cell);
}

DepthEstimation::~DepthEstimation() { End(); }

// Ends the threads, then what they work on
void DepthEstimation::End() {
  {   // under both locks: a thread that has just found nothing to do and is about to wait would miss the call below and never end
    std::scoped_lock lock(mutex_, pub_mutex_);
    stop_ = true;
  }
  cv_set_.notify_all();
  cv_ready_.notify_all();
  cv_pub_.notify_all();
  { std::lock_guard<std::mutex> lock(alarm_mutex_); }   // (a thread that has just looked at stop_ is waiting from here on)
  cv_alarm_.notify_all();
  if (alarm_thread_.joinable()) alarm_thread_.join();
  if (prep_thread_.joinable()) prep_thread_.join();
  if (gpu_thread_.joinable()) gpu_thread_.join();
  if (pub_thread_.joinable()) pub_thread_.join();
  if (pose_thread_.joinable()) pose_thread_.join();
  if (decoders_) decoders_->Finish();   // the images that are still in work: their jobs give a part of it to decoders_, so the pointer has to stay until they have ended
  decoders_.reset();
  builders_.reset();
  early_.reset();      // these two give their image buffers back to this node, so they go first
  newest_.reset();
}

void DepthEstimation::DeclareParameters() {
  topics_ = declare_parameter<std::vector<std::string>>(
      "input_image_topics", {"/oak_ffc_4p_driver_node/CAM_A/compressed", "/oak_ffc_4p_driver_node/CAM_B/compressed",
                             "/oak_ffc_4p_driver_node/CAM_C/compressed", "/oak_ffc_4p_driver_node/CAM_D/compressed"});
  use_compressed_ = declare_parameter<bool>("use_compressed_image", true);
  const std::string policy = declare_parameter<std::string>("sync_policy", "exact");
  approx_sync_ = policy == "approx" || policy == "approximate";
  if (!approx_sync_ && policy != "exact") throw std::runtime_error("sync_policy must be exact or approx, not '" + policy + "'");
  sync_slop_ = declare_parameter<double>("sync_slop_seconds", 0.005);
  calibration_file_ = declare_parameter<std::string>("calibration_file", "");
  lens_terms_file_ = declare_parameter<std::string>("lens_terms_file", "");
  theta_max_ = declare_parameter<std::vector<double>>("lens_theta_max", {0.0, 0.0, 0.0, 0.0});
  fov_limit_deg_ = declare_parameter<double>("lens_fov_limit_deg", 103.0);
  camera_distance_ = declare_parameter<double>("camera_distance", 0.0);
  body_from_calib_ = declare_parameter<std::vector<double>>("body_from_calib", std::vector<double>{});
  body_mask_dir_ = declare_parameter<std::string>("body_mask_dir", "");
  depth_mode_ = declare_parameter<std::string>("depth_mode", "refine");
  // WHICH VERSION FLIES: f10 (2026-12-24), f9 (2026-12-23), f8 (2026-12-21, the default) or f7 (the first one). f9 is more than its weights: it comes with the cloud rule that it was tuned
  // with, the handling of covered cameras, the quick decoder and the pace that follows the map builder. The parameters below that are declared with f9_ have these
  // defaults with f9 only, so that f8 and f7 give the clouds of the version of 2026-12-21, at its pace (docs/changes.md). f10 has f9's defaults, and its own cloud rule:
  // it gives every value a probability and says itself where an uncertain ray may end (sure_or_safe.hpp)
  network_ = declare_parameter<std::string>("network", "f10");                 // (f8 until 2026-12-24; f8 still takes over where the engine of f10 or f9 cannot run: fast_engine)
  engine_path_ = declare_parameter<std::string>("engine_path", "");
  // The fast engine (docs/engines.md) is the engine of f9. If it cannot run here: auto (default) = f8 takes over, and the log says so; true = the node stops; false = it is
  // not even tried. A yaml or launch value true / false arrives as a bool, auto as a string.
  rcl_interfaces::msg::ParameterDescriptor any;
  any.dynamic_typing = true;
  any.description = "auto | true | false";
  const rclcpp::ParameterValue fast = declare_parameter("fast_engine", rclcpp::ParameterValue(std::string("auto")), any);
  fast_engine_ = fast.get_type() == rclcpp::ParameterType::PARAMETER_BOOL ? (fast.get<bool>() ? "true" : "false") : fast.get_type() == rclcpp::ParameterType::PARAMETER_STRING ? fast.get<std::string>() : "?";
  for (char& c : fast_engine_) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (fast_engine_ != "auto" && fast_engine_ != "true" && fast_engine_ != "false") throw std::runtime_error("fast_engine must be auto, true or false");
  f9_ = engine_path_.empty() ? F7Pipeline::IsFastNetwork(network_) : F7Pipeline::IsFastEngineFile(engine_path_) || fast_engine_ == "true";      // (an engine given by hand: by its name)
  name_ = engine_path_.empty() ? network_ : F7Pipeline::FastNetworkOf(engine_path_);
  f10_ = f9_ && name_ == "f10";
  models_dir_ = declare_parameter<std::string>("models_dir", "");
  // The second look (docs/how_it_works.md): one more pair per set in the fast engine, where something thin was near. Off by default.
  second_look_ = declare_parameter("second_look", false);
  refine_model_ = declare_parameter<std::string>("refine_model", "");
  refine_model2_ = declare_parameter<std::string>("refine_model2", "");
  protect_model_ = declare_parameter<std::string>("protect_model", "");
  protect_threshold_ = declare_parameter<double>("protect_threshold", 0.0);
  disp_offset_ = declare_parameter<double>("disp_offset", 0.0);
  frame_id_ = declare_parameter<std::string>("pointcloud_frame_id", "drone_centroid");
  publish_combined_ = declare_parameter<bool>("publish_combined_pointcloud", true);
  combined_topic_ = declare_parameter<std::string>("combined_pointcloud_topic", "/depth/pointcloud/combined");
  publish_cameras_ = declare_parameter<bool>("publish_camera_pointclouds", false);
  camera_topic_prefix_ = declare_parameter<std::string>("camera_pointcloud_topic_prefix", "/depth/pointcloud/cam_");
  cloud_opt_.trust_min = static_cast<float>(declare_parameter<double>("trust_min", 0.9));
  cloud_opt_.range_min = static_cast<float>(declare_parameter<double>("range_min", 0.3));
  cloud_opt_.range_max = static_cast<float>(declare_parameter<double>("range_max", 40.0));
  // Limits that make no sense give a cloud without points, and a map builder takes that for free space
  if (!(cloud_opt_.trust_min >= 0.f && cloud_opt_.trust_min <= 1.f)) throw std::runtime_error("trust_min must lie between 0 and 1");
  if (!(cloud_opt_.range_min >= 0.f && cloud_opt_.range_max > cloud_opt_.range_min)) throw std::runtime_error("range_min must not be negative and range_max must be larger than range_min");
  cloud_opt_.stride = static_cast<int>(declare_parameter<int>("point_stride", 1));
  cloud_opt_.keep_filled = declare_parameter<bool>("keep_filled_pixels", false);
  // The safe cloud (on by default since 2026-12-21): pixels measured without trust become points at the nearest continuation of
  // the trusted surfaces within safe_fill_radius window pixels (docs/how_it_works.md). false: only trusted pixels give points.
  const bool safe_cloud = declare_parameter<bool>("safe_cloud", true);
  const int safe_radius = static_cast<int>(declare_parameter<int>("safe_fill_radius", 8));
  if (safe_radius > 40) throw std::runtime_error("safe_fill_radius is given in window pixels (2.2 per degree) and must not be larger than 40");
  cloud_opt_.safe_fill_radius = safe_cloud ? std::max(1, safe_radius) : 0;
  // A camera whose picture shows nothing (covered lens, no light) or a pair that measures next to nothing (fogged lens; covered_camera.hpp): voxel size [m] of the map
  // builder that reads the cloud, 0 = off
  covered_voxel_ = declare_parameter<double>("covered_camera_voxel", f9_ ? 0.2 : 0.0);
  if (!(covered_voxel_ == 0 || (covered_voxel_ >= 0.05 && covered_voxel_ <= 1))) throw std::runtime_error("covered_camera_voxel must be 0 (off) or 0.05 to 1 m");
  // Own reading or safe value (own_or_fill.hpp): beside a nearer surface a reading needs more trust, 5 - 8 pixels away from it less, and an
  // uncertain reading inside safe_near_range gives a point where nothing else does. false: one limit for every pixel (trust_min), the rule of 2026-12-21.
  cloud_opt_.own_rule = declare_parameter<bool>("own_reading_rule", f9_);
  cloud_opt_.rule.near_range = static_cast<float>(declare_parameter<double>("safe_near_range", 4.0));
  cloud_opt_.rule.near_trust = static_cast<float>(declare_parameter<double>("safe_near_trust", 0.10));
  cloud_opt_.rule.near_trust_filled = static_cast<float>(declare_parameter<double>("safe_near_trust_filled", 0.10));
  // Sparse points: at most one per cell of this size [m]; they keep a map's rays out without marking an obstacle. 0 = off.
  const double usual = f10_ ? 0.14 : 0.1, sparse = declare_parameter<double>("safe_sparse_cell", usual);
  cloud_opt_.sparse_cell = sparse > 0 ? static_cast<float>(std::max(0.05, sparse)) : 0.f;
  // f10: the probability that something stands in front of a stop. The network has learned the safe distances for three of them (direct_stages.cu): the larger one leaves more free space near blank
  // walls and misses more thin things, the smaller one the other way round
  safe_share_ = declare_parameter<double>("safe_share", static_cast<double>(kSafeShare));
  if (std::none_of(std::begin(kSafeShares), std::end(kSafeShares), [this](float s) { return std::abs(safe_share_ - s) < 1e-3; })) throw std::runtime_error("safe_share must be 0.05, 0.1 or 0.25");
  cloud_opt_.sparse_trust = static_cast<float>(declare_parameter<double>("safe_sparse_trust", 0.4));   // uncertain own readings below this trust (1 = all of them)
  cloud_opt_.stop_factor = static_cast<float>(std::min(1.0, std::max(0.3, declare_parameter<double>("safe_stop_factor", 0.8))));   // the thinned ones stand at this share of the distance read
  cloud_opt_.front_stops = declare_parameter<bool>("safe_front_stops", true);                          // a thinned point where the nearest continuation lies in front of the pixel's point
  cloud_opt_.front_gap = static_cast<float>(std::max(0.0, declare_parameter<double>("safe_front_gap", 0.1)));   // [m] where it lies at least this much nearer
  cloud_opt_.rule.guard_gap = static_cast<float>(std::max(0.0, declare_parameter<double>("safe_guard_gap", 0.1)));   // [m] the same in front of an own reading below trust_min (a large number: none there)
  cloud_opt_.sparse_edge = declare_parameter<bool>("safe_sparse_edge", true);                          // safe values in place of a trusted reading beside a nearer surface
  cloud_opt_.sparse_weak = declare_parameter<bool>("safe_sparse_weak", false);                         // safe values that rest on little
  cloud_opt_.sparse_fill = declare_parameter<bool>("safe_sparse_fill", false);                         // all safe values
  // Settings for comparisons on the ground. In flight they are dangerous, because a map builder clears every direction without a point up to the border of its map
  // (f10 has a rule of its own, which uses safe_near_range, but neither own_reading_rule nor safe_near_trust. Written so that nan is named too)
  const bool own = cloud_opt_.own_rule || f10_, short_range = own && !(cloud_opt_.rule.near_range >= 4.f), high_trust = own && !f10_ && !(cloud_opt_.rule.near_trust <= 0.15f);
  if (cloud_opt_.safe_fill_radius == 0 || (f9_ && !own) || short_range || high_trust)
    RCLCPP_WARN(get_logger(), "NOT FOR FLIGHTS: %s: uncertain readings close to the drone give no point, and the map loses parts of near obstacles (docs/how_it_works.md)",
                cloud_opt_.safe_fill_radius == 0 ? "safe_cloud is false (own_reading_rule is off with it)" : !own ? "own_reading_rule is false, and network f9 needs it"
                : short_range ? "safe_near_range is less than 4 m" : "safe_near_trust is more than 0.15 (default 0.1)");
  else if (own && sparse > 0.2)
    RCLCPP_WARN(get_logger(), "NOT FOR FLIGHTS: safe_sparse_cell %.2f m is larger than a voxel of the map (0.2 m): voxels stay without a point, and uncertain near surfaces are cleared "
                "(default %.2f)", sparse, usual);
  if (cloud_opt_.range_max < 10.f)
    RCLCPP_WARN(get_logger(), "NOT FOR FLIGHTS: range_max %.1f m: what is farther away gives no point, and the map takes the whole direction for free, up to its border "
                "(7.3 m in the fleet's map)", cloud_opt_.range_max);
  if (cloud_opt_.range_min > 0.5f)
    RCLCPP_WARN(get_logger(), "NOT FOR FLIGHTS: range_min %.2f m: a surface nearer than that gets its points AT that distance, BEHIND the surface, and the map loses it (default 0.3; parts of the drone "
                "are hidden with a body mask)", cloud_opt_.range_min);
  if (f9_ && covered_voxel_ == 0)
    RCLCPP_WARN(get_logger(), "NOT FOR FLIGHTS: covered_camera_voxel is 0: a covered, black or fogged camera walls the drone in with false points, and the map loses the obstacles on "
                "its side");
  if (cloud_opt_.stride > 1)
    RCLCPP_WARN(get_logger(), "NOT FOR FLIGHTS: point_stride %d: the map marks an obstacle from 10 points per voxel on, and most surfaces beyond 3 m do not get them any more",
                cloud_opt_.stride);
  debug_grid_ = declare_parameter<bool>("debug_grid", false);
  debug_every_ = std::max<int>(1, declare_parameter<int>("debug_grid_every", 3));
  verbose_ = declare_parameter<bool>("verbose", false);
  gpu_pre_ = declare_parameter<bool>("gpu_preprocessing", true);
  // Decode the images while the others of their set are still arriving, and JPEG images with the package's own decoder (the same pixels as OpenCV's, bit for bit:
  // checked at the start). false: with OpenCV, when the set is complete. The clouds are the same.
  fast_decode_ = declare_parameter<bool>("fast_decode", f9_);
  // At most so many clouds per second (README "Before you fly"), for the map builder that reads them; the other image sets are left out before they are decoded.
  // f8 and f7 have no limit: with their standard engines the network itself is slower than the cameras
  rcl_interfaces::msg::ParameterDescriptor number;
  number.dynamic_typing = true;                                                // (15 as well as 15.0)
  number.description = "clouds per second at most, 0 = one for every image set";
  const rclcpp::ParameterValue rate = declare_parameter("max_rate", rclcpp::ParameterValue(f9_ ? 15.0 : 0.0), number);
  max_rate_ = rate.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER ? static_cast<double>(rate.get<int64_t>()) : rate.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE ? rate.get<double>() : -1;
  if (!limit_.Set(max_rate_)) throw std::runtime_error("max_rate must be 0 (a cloud for every image set) or at least 2 clouds per second");
  // ... unless the map builder keeps up with a cloud for every image set, by the times of its maps (map_pace.hpp). false: max_rate whatever it does
  listen_ = declare_parameter<bool>("max_rate_auto", true);
  if (f10_) pace_.SetsMayWait(0.75, 37.8);                                     // every set of cameras that send 25 per second, 5 of 6 at 30 per second (one waits up to 25 ms). 37.8 ms: the pace of its first weights;
                                                                               // its 34 ms of today leave the map builder 33 ms per cloud this way and the graphics processor a reserve (map_pace.hpp)
  // Hold a finished cloud until the drone's pose for its stamp has arrived (pose_wait.hpp): for a map builder that throws clouds without a pose away
  wait_for_pose_ = declare_parameter<bool>("wait_for_pose", false);
  // The cloud for a map of voxels (map_cloud.hpp, docs/map_builder.md): with the pose of the cloud's frame from /tf the points are sorted into the map's own voxels. A voxel keeps its
  // readings when it has map_min_points of them; any other voxel that holds something gets ONE point, which ends the map's rays and marks nothing. And the readings in the zone of
  // another drone whose place is known only end rays. auto: with network f10
  {
    const std::string on = declare_parameter<std::string>("map_cloud", "auto");
    if (on != "auto" && on != "true" && on != "false") throw std::runtime_error("map_cloud must be auto, true or false");
    map_cloud_ = on == "true" || (on == "auto" && f10_);
    map_frame_ = declare_parameter<std::string>("map_frame", "world");                       // the map's frame: the parent frame of the poses on /tf
    map_opt_.voxel = declare_parameter<double>("map_voxel_size", 0.1);                       // the map builder's voxel_size and min_points_per_voxel; what it says itself counts (it is asked)
    map_opt_.min_points = static_cast<int>(declare_parameter<int>("map_min_points", 2));
    map_opt_.half_xy = declare_parameter<double>("map_half_xy", 5.3);                        // [m] the part of the map around the drone that is sorted (the fleet's window: 10 x 10 x 4 m)
    map_opt_.half_z = declare_parameter<double>("map_half_z", 2.3);
    // Another drone's zone: readings within drone_zone_side of the line of sight through its place and within drone_zone_along + drone_zone_d2 d^2 of that place along the line (d: its
    // distance) only end rays. Measured on the four-drone flight of 18 December 2026 (docs/map_builder.md): what the network reads of a drone lies within 0.2 m of that line, and along
    // it the range noise grows with the square of the distance
    map_opt_.zone_side = declare_parameter<double>("drone_zone_side", 0.35);
    map_opt_.zone_along = declare_parameter<double>("drone_zone_along", 0.35);
    map_opt_.zone_d2 = declare_parameter<double>("drone_zone_d2", 0.05);
    map_wait_ms_ = declare_parameter<double>("map_pose_wait_ms", 15.0);                      // so long a finished image set waits for the pose of its stamp
    // The other drones: their frames on /tf (children of map_frame). "auto": the drones that the map builder cuts out of the cloud itself (its swarm_frames; it is asked). Until it has
    // answered, and beside a map builder that has no such list, NO drone is taken out here: a reading in a zone cannot mark any more, so a drone that the map builder would leave in the
    // cloud must not be taken out. "names": every frame that is named like the cloud's own frame with another number (nxt3 -> nxt1, nxt10, ..), whatever the map builder does (for
    // tests without one); "none": no zones; else the frames themselves
    drone_frames_ = declare_parameter<std::vector<std::string>>("other_drones", std::vector<std::string>{"auto"});
    drones_ask_ = drone_frames_.size() == 1 && drone_frames_[0] == "auto";
    drones_auto_ = drone_frames_.size() == 1 && drone_frames_[0] == "names";
    // Drones that are placed through relative localisation only: the map builder cuts them out of the cloud only while they are tracked (its gated_frames, announced on its
    // tracked_topic), and so does this node (tracked_drones.hpp). "auto": as the map builder says; "none" / "": no drone is gated, no topic
    std::vector<std::string> gated = declare_parameter<std::vector<std::string>>("gated_drones", std::vector<std::string>{"auto"});
    tracked_topic_ = declare_parameter<std::string>("tracked_topic", "auto");
    tracked_timeout_ = declare_parameter<double>("tracked_timeout_s", 0.5);
    gated_ask_ = gated.size() == 1 && gated[0] == "auto";
    tracked_ask_ = tracked_topic_ == "auto";
    if (gated_ask_ || (gated.size() == 1 && (gated[0] == "none" || gated[0].empty()))) gated.clear();
    if (tracked_ask_ || tracked_topic_ == "none") tracked_topic_.clear();
    if (!(tracked_timeout_ > 0 && tracked_timeout_ <= 10)) throw std::runtime_error("tracked_timeout_s must be more than 0 and at most 10");
    tracked_.Set(gated, tracked_timeout_);
    if (drones_auto_ || drones_ask_ || (drone_frames_.size() == 1 && (drone_frames_[0] == "none" || drone_frames_[0].empty()))) drone_frames_.clear();
    size_t digits = frame_id_.size();
    while (digits > 0 && std::isdigit(static_cast<unsigned char>(frame_id_[digits - 1]))) --digits;
    drone_stem_ = frame_id_.substr(0, digits);
    if (digits == frame_id_.size() || digits == 0) drones_auto_ = false;                     // (a frame without a number at its end, or nothing but a number: no others can be told from it)
    if (!(map_opt_.voxel >= 0.02 && map_opt_.voxel <= 1) || map_opt_.min_points < 1 || map_opt_.min_points > 255) throw std::runtime_error("map_voxel_size must be 0.02 to 1 m, map_min_points 1 to 255");
    if (!(map_opt_.half_xy >= 1 && map_opt_.half_xy <= 12 && map_opt_.half_z >= 0.5 && map_opt_.half_z <= 6)) throw std::runtime_error("map_half_xy must be 1 to 12 m, map_half_z 0.5 to 6 m");
    if (!(map_opt_.zone_side >= 0 && map_opt_.zone_side <= 2 && map_opt_.zone_along >= 0 && map_opt_.zone_along <= 2 && map_opt_.zone_d2 >= 0 && map_opt_.zone_d2 <= 0.5))
      throw std::runtime_error("drone_zone_side and drone_zone_along must be 0 to 2 m, drone_zone_d2 0 to 0.5 per m");
    if (!(map_wait_ms_ >= 0 && map_wait_ms_ <= 100)) throw std::runtime_error("map_pose_wait_ms must be 0 to 100");
    if (MapCloud::Fit(&map_opt_))
      RCLCPP_WARN(get_logger(), "map_cloud: so many voxels of %.2f m cannot be sorted: only %.1f m to the sides and %.1f m up and down are (map_half_xy, map_half_z)", map_opt_.voxel, map_opt_.half_xy,
                  map_opt_.half_z);
  }
  info_hfov_deg_ = declare_parameter<double>("camera_info_hfov_deg", 110.0);
  info_vfov_deg_ = declare_parameter<double>("camera_info_vfov_deg", 100.0);
  info_tilt_deg_ = declare_parameter<double>("camera_info_tilt_deg", 8.0);
  info_cones_ = static_cast<int>(declare_parameter<int>("camera_info_cones", 4));
  // The network on finer columns for all four pairs (docs/how_it_works.md): 2 = twice the column rate, 1 = the standard rate.
  // 0 (the default) = 2 with the networks f10, f9 and f8 in the modes f7 and refine, else 1 (see Load()).
  columns_ = declare_parameter<double>("columns", 0.0);
  columns_grid_w_ = static_cast<int>(declare_parameter<int>("columns_grid_w", 0));
  // The calibration alarm (docs/calibration_and_masks.md): a warning in the log and on /diagnostics when the calibration file does not fit the cameras any more. It changes no point.
  alarm_ = declare_parameter<bool>("calibration_alarm", true);
  alarm_limit_ = declare_parameter<double>("calibration_alarm_limit_deg", 0.0);      // 0 = the default (CalibrationWatch::Options)
  alarm_period_ = std::max(0.1, declare_parameter<double>("calibration_alarm_period", 1.0));
  alarm_map_ = declare_parameter<std::string>("calibration_alarm_map", "");          // "" = beside the calibration file, <its name>.row_map.yaml
  alarm_write_map_ = declare_parameter<bool>("calibration_alarm_write_map", false);
  alarm_ = alarm_ && gpu_pre_;                                                       // (without it the images do not stay in one place)
}

void DepthEstimation::Load() {
  if (topics_.size() != 4) throw std::runtime_error("input_image_topics must list exactly 4 topics (cam0..cam3 of the calibration)");
  if (theta_max_.size() != 4) throw std::runtime_error("lens_theta_max must have 4 values (0 = not used)");
  const std::string share = ament_index_cpp::get_package_share_directory("depth_estimation_ros2");
  if (calibration_file_.empty()) calibration_file_ = share + "/config/calibration/kalibr_imucam_chain.yaml";
  const std::string models = models_dir_.empty() ? share + "/models" : models_dir_;
  if (!F7Pipeline::KnownNetwork(network_)) throw std::runtime_error("network must be f10, f9, f8 or f7, not '" + network_ + "'");
  const bool own_engine = !engine_path_.empty();
  if (!own_engine) engine_path_ = models + "/" + F7Pipeline::EngineFileForMode(depth_mode_, network_);
  // columns: 0 = the default of the network and the mode: twice the column rate with f10, f9 and f8 in the modes f7 and refine (the engine
  // <engine name>_c20.plan), else the standard rate: f7 has no weights for finer columns, refinement 4 runs at the standard rate,
  // and an engine given as engine_path is taken to be a standard one unless its name (*_ops.plan: a fast engine) or columns says otherwise.
  const bool columns_auto = columns_ == 0.0;
  if (columns_auto) columns_ = (own_engine ? f9_ : network_ != "f7") && depth_mode_ != "refine4" ? 2.0 : 1.0;
  if (columns_ != 1.0) {
    if (columns_ != 1.5 && columns_ != 2.0) throw std::runtime_error("columns must be 1, 1.5 or 2 (0 = the default of the network and the mode)");
    if (depth_mode_ == "refine4") throw std::runtime_error("depth_mode refine4 does not run with finer columns: set columns:=1, or use refine or f7");
    if (!own_engine && network_ == "f7") throw std::runtime_error("finer columns need network f10, f9 or f8 (f7 has no weights for them): set columns:=1 or network:=f8");
    if (columns_grid_w_ == 0) columns_grid_w_ = columns_ == 1.5 ? 384 : 512;
    if (!own_engine) engine_path_.insert(engine_path_.size() - 5, columns_ == 1.5 ? "_c15" : "_c20");
  }
  if (!refine_model_.empty() && refine_model_ != "auto" && refine_model_[0] != '/') refine_model_ = models + "/" + refine_model_;
  if (!refine_model2_.empty() && refine_model2_[0] != '/') refine_model2_ = models + "/" + refine_model2_;
  if (!protect_model_.empty() && protect_model_[0] != '/') protect_model_ = models + "/" + protect_model_;

  // the lens terms belong to the calibration: the right file without them gives distances that are 7 - 17 % off (our drones, inside 5 m)
  if (lens_terms_file_ == "none")
    lens_terms_file_.clear();
  else if (lens_terms_file_.empty())
    lens_terms_file_ = LensTermsBeside(calibration_file_);
  CalibOptions co;
  for (int k = 0; k < 4; ++k) co.theta_max[k] = theta_max_[k];
  co.fov_limit_deg = fov_limit_deg_;
  co.body_from_calib = body_from_calib_;
  co.lens_terms_file = lens_terms_file_;
  RCLCPP_INFO(get_logger(), "Calibration: %s%s", calibration_file_.c_str(), lens_terms_file_.empty() ? ", without lens terms" : (" + lens terms " + lens_terms_file_).c_str());
  rig_ = LoadRigCalibration(calibration_file_, co);

  std::array<cv::Mat, 4> keep;
  if (!body_mask_dir_.empty()) {
    std::array<const uint8_t*, 4> mask;
    for (int k = 0; k < 4; ++k) {
      const std::string p = body_mask_dir_ + "/cam" + std::to_string(k) + ".png";
      keep[k] = cv::imread(p, cv::IMREAD_GRAYSCALE);
      if (keep[k].empty()) throw std::runtime_error("body_mask_dir is set but " + p + " cannot be read");
      cv::threshold(keep[k], keep[k], 127, 255, cv::THRESH_BINARY);
      if (keep[k].cols != rig_.cam[k].width || keep[k].rows != rig_.cam[k].height)
        throw std::runtime_error("body mask " + p + " is " + std::to_string(keep[k].cols) + " x " + std::to_string(keep[k].rows) + " pixels, the pictures of the camera are " +
                                 std::to_string(rig_.cam[k].width) + " x " + std::to_string(rig_.cam[k].height));
      mask[k] = keep[k].data;
    }
    // A mask of the drone's own parts hides next to nothing of the view (0 to 0.4 % on the fleet's airframe). One that hides more was made for several drones or other
    // cameras, sits too high, or is old: what it hides has no points, and a map builder may take that for free space.
    const HiddenView hidden = HiddenByMasks(rig_, mask);
    const char* from = body_mask_dir_.find("/config/calibration/body_masks/") != std::string::npos ? " (made on this drone)"
                       : body_mask_dir_.find("/config/body_masks/") != std::string::npos ? " (from the package)" : "";
    if (hidden.all < 0.01)
      RCLCPP_INFO(get_logger(), "Body masks: %s/cam{0..3}.png%s: they hide %.1f %% of the view (the drone's own parts)", body_mask_dir_.c_str(), from, 100 * hidden.all);
    else
      RCLCPP_WARN(get_logger(), "Body masks: %s/cam{0..3}.png%s HIDE %.0f %% OF THE VIEW (%.0f %% of what lies 12 to 42 deg below the horizon): the floor and low obstacles there give NO "
                  "POINTS, and a map builder may take them for free space. A mask of the drone's own parts hides less than 1 %%: this one was made for several drones or for other cameras, "
                  "sits too high, or is old. body_mask:=own (the drone's own mask, else none) is better (docs/calibration_and_masks.md)", body_mask_dir_.c_str(), from, 100 * hidden.all, 100 * hidden.floor);
  } else {
    RCLCPP_INFO(get_logger(), "Body masks: none, the whole view is measured. On the fleet's airframe the propeller guard lies below it; close points that stay at the same place around "
                "the drone in flight mean that parts of the drone are in view: make a mask then (docs/calibration_and_masks.md)");
  }
  if (!gpu_pre_) pre_ = std::make_unique<PiecePreprocessor>(rig_, keep);
  for (int k = 0; k < 4; ++k) {
    const CameraCalib& c = rig_.cam[k];
    RCLCPP_INFO(get_logger(), "  cam%d <- %s: %dx%d, looks at azimuth %+.1f deg, centre (%+.3f, %+.3f, %+.3f) m, lens limit %.1f deg", k,
                topics_[k].c_str(), c.width, c.height, c.azimuth * 180 / f7::kPi, c.C[0], c.C[1], c.C[2], c.theta_limit * 180 / f7::kPi);
  }
  // the network expects the ring order cam0 -> cam1 -> cam2 -> cam3 with neighbours about 90 deg apart
  for (int k = 0; k < 4; ++k) {
    double d = rig_.cam[k].azimuth - rig_.cam[(k + 1) % 4].azimuth;
    d = std::remainder(d, 2 * f7::kPi);
    if (std::fabs(std::fabs(d) - f7::kPi / 2) > 25.0 * f7::kPi / 180)
      RCLCPP_WARN(get_logger(), "cam%d and cam%d look %.0f deg apart (expected about 90): check the calibration and the topic order", k, (k + 1) % 4,
                  std::fabs(d) * 180 / f7::kPi);
  }
  // A pair's distances grow with the distance between its two cameras, and neither the picture rows nor the calibration alarm can show an error there. The cameras stand in a square, so
  // the four neighbour distances are about equal (longest / shortest 1.01 to 1.08 in 18 good files of four drones); a self-calibration that went wrong gave 0.39, 0.15, 0.22 and 0.23 m
  double gap[4];
  for (int k = 0; k < 4; ++k) {
    const double *p = rig_.cam[k].C, *n = rig_.cam[(k + 1) % 4].C;
    gap[k] = std::sqrt((p[0] - n[0]) * (p[0] - n[0]) + (p[1] - n[1]) * (p[1] - n[1]) + (p[2] - n[2]) * (p[2] - n[2]));
  }
  // All four wrong by one factor (another unit, another drone) are only seen against the drone's own value, camera_distance: in the good files of nxt3, nxt6 and nxt10 each distance is within 4 % of 0.15 m.
  const double shortest = *std::min_element(gap, gap + 4), longest = *std::max_element(gap, gap + 4), own = camera_distance_;
  if (longest > 1.15 * shortest || (own > 0 && (longest > 1.1 * own || shortest < 0.9 * own))) {
    char drone[96] = "";
    if (own > 0) std::snprintf(drone, sizeof(drone), ": %.3f m by the parameter camera_distance", own);
    RCLCPP_WARN(get_logger(), "THE CALIBRATION FILE MAY BE WRONG: its neighbouring cameras stand %.3f, %.3f, %.3f, %.3f m apart (cam0-1, 1-2, 2-3, 3-0), on the drone these are about equal%s. A pair "
                "whose distance is wrong by a factor measures every obstacle wrong by the same factor, and the calibration alarm cannot see it", gap[0], gap[1], gap[2], gap[3], drone);
  }

  F7Pipeline::Options po;
  po.engine_path = engine_path_;
  po.refine_model = refine_model_;
  po.refine_model2 = refine_model2_;
  po.protect_model = protect_model_;
  po.protect_thr = static_cast<float>(protect_threshold_);
  po.disp_offset = static_cast<float>(disp_offset_);
  po.safe_share = cloud_opt_.safe_fill_radius > 0 ? static_cast<float>(safe_share_) : 0.f;   // (used by networks that give every value a probability: f10)
  po.fair_trust = kFairTrust;                                                      // (the same: an uncertain reading that is more likely right than wrong may mark, if its neighbours agree)
  if (columns_ != 1.0) {
    po.hx = columns_;
    po.grid_w = columns_grid_w_;
    RCLCPP_INFO(get_logger(), "Columns: the network runs at %.1f x the column rate on pair windows of %d columns (%.0f deg)", columns_, columns_grid_w_,
                columns_grid_w_ / (2.2 * columns_));
  } else if (columns_auto) {
    RCLCPP_INFO(get_logger(), "Columns: the standard column rate (finer columns are the default only with the networks f10, f9 and f8 in the modes f7 and refine)");
  }
  std::string merr;
  if (depth_mode_ == "refine4") {   // the shipped configs set refine_model (mode refine's stage): say what is not used, no warning
    std::string unused;
    if (!refine_model_.empty()) unused += " refine_model";
    if (!refine_model2_.empty()) unused += " refine_model2";
    if (!protect_model_.empty()) unused += " protect_model";
    if (protect_threshold_ != 0.0) unused += " protect_threshold";
    if (disp_offset_ != 0.0) unused += " disp_offset";
    if (!unused.empty())
      RCLCPP_INFO(get_logger(), "depth_mode refine4 uses its own files and settings; not used:%s", unused.c_str());
  }
  if (!F7Pipeline::ApplyMode(&po, depth_mode_, models, &merr)) throw std::runtime_error(merr);
  RCLCPP_INFO(get_logger(), "Depth mode: %s (%s)", depth_mode_.c_str(),
              depth_mode_ == "f7" ? "the network alone" : depth_mode_ == "refine" ? f10_ ? "network f10 has its own last stage and runs without the refinement stage; only f8 in its place would run with it" : "network + refinement stage" : "network + refinement 4");
  if (own_engine)
    RCLCPP_INFO(get_logger(), "Network: the engine given as engine_path (%s); the parameter network is not used", engine_path_.c_str());
  else
    RCLCPP_INFO(get_logger(), "Network: %s (%s)%s", network_.c_str(),
                f10_ ? "the version of 2026-12-24: network, cloud rule and pace belong together"
                : f9_ ? "the version of 2026-12-23: network, cloud rule and pace belong together"
                : network_ == "f7" ? "trained with synthetic pictures only"
                                : columns_ != 1.0 ? "trained with synthetic and real pictures, for finer columns" : "trained with synthetic and real pictures",
                f9_ ? "" : ", with the cloud rule and the pace of the version of 2026-12-21. network:=f9 and network:=f10 select the new versions (docs/changes.md)");
  BuildPipeline(po, models, own_engine, keep);
  RCLCPP_INFO(get_logger(), "%s", pipe_->Describe().c_str());
  SetView(keep);
  if (covered_voxel_ > 0) {
    std::array<cv::Mat, 4> hold;
    std::array<const uint8_t*, 4> mask;
    for (int k = 0; k < 4; ++k) {
      hold[k] = keep[k].empty() || keep[k].isContinuous() ? keep[k] : keep[k].clone();
      mask[k] = hold[k].empty() ? nullptr : hold[k].data;
    }
    covered_.Init(rig_, view_, mask, map_cloud_ ? std::min(covered_voxel_, map_opt_.voxel) : covered_voxel_);   // (map_cloud: a keep point for every voxel of the map on the way; they are sorted like the stops)
    // ... and for a cloud that goes out unsorted the keep points at covered_camera_voxel itself, as before: those at the map's finer pitch would come two to a voxel there and mark
    covered_far_ = map_cloud_ && covered_voxel_ > 0 && map_opt_.voxel < covered_voxel_;
    if (covered_far_) covered_unsorted_.Init(rig_, view_, mask, covered_voxel_);
  }
  if (max_rate_ > 0) {
    double best = 1e9;                                                         // the first sets after the start take longer
    for (int i = 0; i < 4; ++i) {
      const auto t0 = Clock::now();
      gpu_pre_ ? pipe_->RunImages(free_pieces_.front(), true, nullptr) : pipe_->Run(free_pieces_.front(), nullptr);
      best = std::min(best, MsSince(t0));
    }
    could_ = 1000.0 / best;
  }
  SetUpAlarm(keep);
  cloud_ = std::make_unique<CloudBuilder>(rig_);
  for (auto& v : xyz_) v.resize(CloudBuilder::kMost * 3);
  if (fast_decode_ && gpu_pre_ && pipe_->image_channels() == 4 && use_compressed_) {
    const int W = pipe_->image_width(), H = pipe_->image_height();
    std::string why = pipe_->CheckReadBlocks(free_pieces_.front());
    std::vector<std::vector<uint8_t>> parts;
    for (int k = 0; k < 4; ++k) parts.push_back(pipe_->ReadBlocks(k));
    if (why.empty()) why = CheckFastJpeg(W, H, parts);
    fast_jpeg_ = why.empty();
    if (fast_jpeg_) covered_.Only(W, parts);
    size_t read = 0;
    for (int k = 0; k < 4 && fast_jpeg_; ++k) {
      jpeg_[k].Only(W, H, parts[k]);
      read += static_cast<size_t>(std::count(parts[k].begin(), parts[k].end(), 1));
    }
    if (fast_jpeg_)
      RCLCPP_INFO(get_logger(), "JPEG images: the package's own decoder, only the %.0f %% of the pixels that the network reads (checked: the same input, and OpenCV's pixels bit for bit); "
                  "other forms and damaged images: OpenCV", 100.0 * read / (4 * parts[0].size()));
    else
      RCLCPP_WARN(get_logger(), "JPEG images: decoded by OpenCV, about 5 ms later (%s)", why.c_str());
  }
}

// Networks f9 and f10 on their engines, the fast ones; f8 and f7 on the standard ones. If f9 (f10) cannot run here (kernel library or engine missing, built for another TensorRT, failed check, a
// setting that it does not know), that is an ERROR in the log, and f8 takes over: slower and less accurate, with all the other settings of f9 (fast_engine true: the node stops).
void DepthEstimation::BuildPipeline(const F7Pipeline::Options& standard, const std::string& models, bool own_engine, const std::array<cv::Mat, 4>& keep) {
  slow_reason_.clear();
  fast_ = false;
  if (!f9_) {
    if (fast_engine_ == "true") throw std::runtime_error("fast_engine is true, but only the networks f9 and f10 run on the fast engine: set network:=f9 or network:=f10, or leave fast_engine out");
  } else if (fast_engine_ == "false") {
    if (own_engine) throw std::runtime_error("fast_engine is false, but engine_path names a fast engine (" + engine_path_ + "): leave one of the two out");
    slow_reason_ = "fast_engine is false";
    RCLCPP_WARN(get_logger(), "NETWORK f8 RUNS INSTEAD OF %s: %s needs the fast engine, and fast_engine is false. The other settings are those of f9; network:=f8 is the version of 2026-12-21 as it was", name_.c_str(), name_.c_str());
  } else {
    std::string why, file = own_engine ? engine_path_ : F7Pipeline::FastEngineFile(depth_mode_, network_, columns_);
    auto start = [&](const std::string& engine) {                             // the fast form with this engine, checked
      F7Pipeline::Options po = standard;
      F7Pipeline::SetFast(&po, engine);
      pipe_ = std::make_unique<F7Pipeline>(po, rig_);
      pipe_->EnableGpuPieces(rig_, keep);
      std::string report;
      const std::string wrong = pipe_->SelfTest(&report);
      if (!wrong.empty()) throw std::runtime_error(wrong);
      for (int i = 0; i < kBuffers + alarm_; ++i) free_pieces_.push_back(pipe_->AllocImages());   // in here: what cannot be allocated leads to the standard engine as well
      fast_ = true;
      RCLCPP_INFO(get_logger(), "Fast engine: self-test passed (%s)", report.c_str());
    };
    if (file.empty())
      why = "it exists for columns 2 and the modes f7 and refine only";
    else if (!own_engine)
      file = models + "/" + file;
    if (why.empty() && !gpu_pre_) why = "gpu_preprocessing is false";
    if (why.empty()) why = F7Pipeline::WhyNotFast(standard);
    if (why.empty()) {
      if (second_look_ && !own_engine && !f10_) {                                     // the engine with the second look; if it cannot run, the one without it
        const std::string look = models + "/" + F7Pipeline::FastEngineFile(depth_mode_, network_, columns_, true);
        try {
          if (!std::ifstream(look).good()) throw std::runtime_error("its engine " + look + " is missing");
          start(look);
          RCLCPP_INFO(get_logger(), "SECOND LOOK: on. Every set has a fifth picture pair, where the set before showed thin things near the drone. It costs about 7 ms of GPU time per set on an Orin NX at 612 MHz; second_look: false switches it off");
          return;
        } catch (const std::exception& e) {
          free_pieces_.clear();
          pipe_.reset();
          RCLCPP_ERROR(get_logger(), "THE SECOND LOOK CANNOT RUN: %s. The fast engine without it takes over: the depth is the one of second_look: false. "
                       "'python3 scripts/download_models.py' installs the shipped engine for an Orin; 'python3 scripts/build_engine.py --network f9 --second-look' makes one (the first time half an hour and more on an Orin NX)", e.what());
        }
      }
      try {
        start(file);
        if (second_look_ && f10_) RCLCPP_WARN(get_logger(), "SECOND LOOK: OFF, although second_look is true: only network f9 has it");
        else if (second_look_ && own_engine) RCLCPP_WARN(get_logger(), "SECOND LOOK: second_look is not used, because engine_path names the engine (with the second look: a file made by build_engine.py --network f9 --second-look)");
        return;
      } catch (const std::exception& e) {
        free_pieces_.clear();                                                // (they belong to the pipeline)
        pipe_.reset();
        why = e.what();
      }
    }
    if (own_engine) throw std::runtime_error("engine_path names a fast engine (" + file + "), which cannot run here: " + why);      // (there is no other one to go back to)
    if (fast_engine_ == "true") throw std::runtime_error("network " + name_ + " cannot run, and fast_engine is true: " + why + " (docs/engines.md)");
    slow_reason_ = why;
    RCLCPP_ERROR(get_logger(),
                 "NETWORK %s CANNOT RUN: %s. Network f8 takes over: less accurate, only about 15 clouds per second on an Orin NX at 612 MHz. Do not fly with it: "
                 "repair it (docs/engines.md), or go back to the version of 2026-12-21 with network:=f8",
                 name_.c_str(), why.c_str());
  }
  if (second_look_) RCLCPP_WARN(get_logger(), "SECOND LOOK: OFF, although second_look is true: only network f9 has it");
  pipe_ = std::make_unique<F7Pipeline>(standard, rig_);
  if (gpu_pre_) pipe_->EnableGpuPieces(rig_, keep);
  for (int i = 0; i < kBuffers + alarm_; ++i) free_pieces_.push_back(gpu_pre_ ? pipe_->AllocImages() : pipe_->AllocPieces());
}

void DepthEstimation::Subscribe() {
  const auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable();
  for (int k = 0; k < 4; ++k) {
    if (use_compressed_) {
      sub_compressed_[k] = create_subscription<sensor_msgs::msg::CompressedImage>(
          topics_[k], qos, [this, k](sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) { OnCompressed(k, msg); });
    } else {
      sub_raw_[k] = create_subscription<sensor_msgs::msg::Image>(
          topics_[k], qos, [this, k](sensor_msgs::msg::Image::ConstSharedPtr msg) { OnRaw(k, msg); });
    }
  }
  RCLCPP_INFO(get_logger(), "Subscribed to 4 %s image topics (%s stamps)", use_compressed_ ? "compressed" : "raw",
              approx_sync_ ? "approximately equal" : "identical");
}

// Decodes an image that has just arrived, into the image buffer of the set it will belong to. Only a start in advance: which images make a set is decided as
// ever (Match), and an image without a place here is decoded with its set.
void DepthEstimation::BeginEarly(int cam, const sensor_msgs::msg::CompressedImage::ConstSharedPtr& msg) {
  if (!fast_decode_ || approx_sync_ || !gpu_pre_) return;
  const int64_t stamp = Ns(msg->header.stamp);
  if (!Wants(stamp)) return;                                                   // max_rate leaves its set out
  if (!early_ || early_->stamp != stamp) {
    if (early_ && stamp < early_->stamp && ++older_ < 8) return;               // a straggler of an older set (many of them: the clock was set back)
    older_ = 0;
    early_.reset();                                                            // a set that is still incomplete makes room
    std::lock_guard<std::mutex> lock(mutex_);
    if (free_pieces_.empty()) return;
    early_ = std::make_shared<Early>(this, stamp, free_pieces_.back());
    free_pieces_.pop_back();
  }
  if (early_->msg[cam]) return;                                                // a second image with this stamp
  uint8_t* const dst = early_->buf + cam * (static_cast<size_t>(pipe_->image_height()) * pipe_->image_width() * pipe_->image_channels());
  early_->msg[cam] = msg;
  early_->job[cam] = decoders_->Run([this, cam, dst, keep = early_]() mutable {
    const std::shared_ptr<Early> set = std::move(keep);                        // for the time of the job only: the set holds the job's future, which holds this function
    return Decode(cam, set->msg[cam].get(), nullptr, dst);
  });
}

void DepthEstimation::GiveBack(uint8_t* buf) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    free_pieces_.push_back(buf);
  }
  cv_set_.notify_one();
}

void DepthEstimation::OnCompressed(int cam, const sensor_msgs::msg::CompressedImage::ConstSharedPtr& msg) {
  image_at_[cam] = SteadyNs();
  try {
    BeginEarly(cam, msg);
  } catch (const std::exception&) {   // no memory for it: decoded with its set
  }
  auto set = std::make_shared<ImageSet>();
  {
    std::lock_guard<std::mutex> lock(sync_mutex_);
    wait_compressed_[cam].push_back(msg);
    if (wait_compressed_[cam].size() > 6) wait_compressed_[cam].pop_front();
    if (!Match(wait_compressed_, Ns(msg->header.stamp), approx_sync_ ? static_cast<int64_t>(sync_slop_ * 1e9) : 0, &set->compressed)) return;
  }
  set->stamp = set->compressed[0]->header.stamp;
  if (early_ && early_->stamp == Ns(set->stamp)) set->early = std::move(early_);
  Offer(std::move(set));
}

void DepthEstimation::OnRaw(int cam, const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  image_at_[cam] = SteadyNs();
  auto set = std::make_shared<ImageSet>();
  {
    std::lock_guard<std::mutex> lock(sync_mutex_);
    wait_raw_[cam].push_back(msg);
    if (wait_raw_[cam].size() > 6) wait_raw_[cam].pop_front();
    if (!Match(wait_raw_, Ns(msg->header.stamp), approx_sync_ ? static_cast<int64_t>(sync_slop_ * 1e9) : 0, &set->raw)) return;
  }
  set->stamp = set->raw[0]->header.stamp;
  Offer(std::move(set));
}

void DepthEstimation::Offer(std::shared_ptr<ImageSet> set) {
  const int64_t at = SteadyNs(), before = set_at_.exchange(at);
  if (before == 0 || at - before > 500000000) sets_since_ = at;                // the cameras have begun (again)
  const int64_t stamp = Ns(set->stamp);
  pace_.Set(stamp);
  if (!Wants(stamp) || pace_.LeaveOut()) {                                     // (LeaveOut: once, before every set becomes a cloud, map_pace.hpp)
    std::lock_guard<std::mutex> slock(stat_mutex_);
    ++stat_.sets_in;
    ++stat_.left_out;
    return;
  }
  limit_.Used(stamp);
  pace_.Used(stamp);
  set->received = now();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    std::lock_guard<std::mutex> slock(stat_mutex_);
    ++stat_.sets_in;
    if (newest_) ++stat_.dropped;  // the previous set was never picked up: the pipeline is slower than the cameras
    std::swap(newest_, set);       // (it ends with this function, not under the lock: Early)
  }
  cv_set_.notify_one();
}

// Decodes / converts one image into dst: its place in the page-locked image buffer of the GPU preprocessing ([4, H, W, 3] BGR; with the fast engine
// [4, H, W, 4] BGRA), or, with gpu_preprocessing off, in the RGBA pieces made on the CPU. "" or what is wrong with it.
std::string DepthEstimation::Decode(int k, const sensor_msgs::msg::CompressedImage* compressed, const sensor_msgs::msg::Image* raw, uint8_t* dst) {
  const int W = gpu_pre_ ? pipe_->image_width() : 0, H = gpu_pre_ ? pipe_->image_height() : 0;
  const bool bgra = gpu_pre_ && pipe_->image_channels() == 4;
  std::lock_guard<std::mutex> lock(decode_mutex_[k]);
  try {
    cv::Mat img;
    auto enc = PiecePreprocessor::Encoding::kBgr;
    if (compressed) {
      const auto& d = compressed->data;
      if (fast_jpeg_) return DecodeImageFast(&jpeg_[k], [this](std::function<void()> f) { decoders_->Run(std::move(f)); }, d.data(), d.size(), W, H, &decoded_[k], dst);
      if (gpu_pre_) return DecodeImage(d.data(), d.size(), W, H, bgra ? 4 : 3, &decoded_[k], dst);
      const std::string incomplete = IncompleteImage(d.data(), d.size());
      if (!incomplete.empty()) return incomplete;
      img = cv::imdecode(cv::Mat(1, static_cast<int>(d.size()), CV_8UC1, const_cast<uint8_t*>(d.data())), cv::IMREAD_COLOR);
      if (img.empty()) return "cannot decode the compressed image";
    } else {
      const auto& m = *raw;
      namespace E = sensor_msgs::image_encodings;
      int type = CV_8UC3;
      if (m.encoding == E::BGR8) {
        enc = PiecePreprocessor::Encoding::kBgr;
      } else if (m.encoding == E::RGB8) {
        enc = PiecePreprocessor::Encoding::kRgb;
      } else if (m.encoding == E::MONO8) {
        enc = PiecePreprocessor::Encoding::kMono;
        type = CV_8UC1;
      } else {
        return "unsupported encoding " + m.encoding + " (bgr8, rgb8 or mono8)";
      }
      if (m.width == 0 || m.height == 0 || m.step < static_cast<size_t>(m.width) * (type == CV_8UC1 ? 1 : 3) || m.data.size() < static_cast<size_t>(m.step) * m.height)
        return "the raw image has fewer bytes than its header says, or a wrong step";
      img = cv::Mat(static_cast<int>(m.height), static_cast<int>(m.width), type, const_cast<uint8_t*>(m.data.data()), m.step);
      if (gpu_pre_) {
        if (img.cols != W || img.rows != H)
          return "image is " + std::to_string(img.cols) + " x " + std::to_string(img.rows) + ", the calibration says " + std::to_string(W) +
                 " x " + std::to_string(H);
        PackImage(img, enc, bgra ? 4 : 3, dst);
        return "";
      }
    }
    pre_->Run(k, img, enc, dst);
    return "";
  } catch (const std::exception& e) {
    return e.what();
  }
}

// The four images of a set in buf: waits for those whose decoding began when they arrived, decodes the others.
bool DepthEstimation::Prepare(ImageSet& set, uint8_t* buf) {
  struct Jobs : std::array<std::future<std::string>, 4> {
    ~Jobs() { for (auto& f : *this) if (f.valid()) f.wait(); }                 // whatever happens: nobody writes into buf behind this function
  } fut;
  const size_t step = gpu_pre_ ? static_cast<size_t>(pipe_->image_height()) * pipe_->image_width() * pipe_->image_channels() : PiecePreprocessor::PieceBytes();
  if (set.early)
    for (int k = 0; k < 4; ++k) fut[k] = std::move(set.early->job[k]);
  for (int k = 0; k < 4; ++k) {
    if (fut[k].valid()) {
      if (set.early->msg[k] == set.compressed[k]) continue;
      fut[k].wait();                                                           // (another image with the same stamp: its place is needed)
    }
    fut[k] = decoders_->Run([this, k, &set, dst = buf + k * step] { return Decode(k, set.compressed[k].get(), set.raw[k].get(), dst); });
  }
  bool ok = true;
  for (int k = 0; k < 4; ++k) {
    const std::string err = fut[k].get();
    if (!err.empty()) {
      ok = false;
      RCLCPP_ERROR_THROTTLE(get_logger(), Steady(), 2000, "cam%d (%s): %s", k, topics_[k].c_str(), err.c_str());
      Lost("cam" + std::to_string(k) + " (" + topics_[k] + "): " + err);
    }
  }
  return ok;
}

void DepthEstimation::PrepLoop() {
  while (!stop_) {
    std::shared_ptr<ImageSet> set;
    uint8_t* pieces = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_set_.wait(lock, [&] { return stop_ || (newest_ && (newest_->early || !free_pieces_.empty())); });
      if (stop_) return;
      set = std::move(newest_);
      newest_.reset();
      if (set->early) {
        pieces = std::exchange(set->early->buf, nullptr);                      // the set's images are (being) decoded into it
      } else {
        pieces = free_pieces_.back();
        free_pieces_.pop_back();
      }
    }
    const auto t0 = Clock::now();
    bool ok = false;
    try {
      ok = Prepare(*set, pieces);
    } catch (const std::exception& e) {   // the system gives no more threads or memory: this set is lost, the node is not
      RCLCPP_ERROR_THROTTLE(get_logger(), Steady(), 2000, "camera images: %s", e.what());
      Lost(std::string("camera images: ") + e.what());
    }
    const unsigned black = ok && gpu_pre_ && covered_voxel_ > 0 ? covered_.Black(pieces, pipe_->image_width(), pipe_->image_height(), pipe_->image_channels()) : 0;
    const double ms = MsSince(t0);
    if (!ok) limit_.NoCloud(Ns(set->stamp));
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!ok) {
        free_pieces_.push_back(pieces);
        std::lock_guard<std::mutex> slock(stat_mutex_);
        ++stat_.bad;
        continue;
      }
      if (have_ready_) {  // the GPU has not taken the previous one yet: replace it (always the newest set)
        free_pieces_.push_back(ready_.pieces);
        std::lock_guard<std::mutex> slock(stat_mutex_);
        ++stat_.dropped;
      }
      ready_.stamp = set->stamp;
      ready_.received = set->received;
      ready_.pieces = pieces;
      ready_.prep_ms = ms;
      ready_.black = black;
      have_ready_ = true;
    }
    cv_ready_.notify_one();
  }
}

void DepthEstimation::GpuLoop() {
  while (!stop_) {
    Prepared in;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_ready_.wait(lock, [&] { return stop_ || have_ready_; });
      if (stop_) return;
      in = ready_;
      have_ready_ = false;
    }
    bool ok = false;
    F7Timing tm;
    F7Pipeline::Output out{};
    try {
      const Busy busy(gpu_since_);
      out = gpu_pre_ ? pipe_->RunImages(in.pieces, true, &tm) : pipe_->Run(in.pieces, &tm);
      ok = true;
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), Steady(), 2000, "pipeline: %s", e.what());
      Lost(std::string("pipeline: ") + e.what());
    }
    // the calibration alarm looks at one set per period: it gets this one with its images when the cloud is out
    if (ok && calib_watch_ && !alarm_busy_ && Clock::now() >= next_look_) {
      next_look_ = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(alarm_period_));
      alarm_busy_ = in.look = true;
    }
    if (!in.look) GiveBack(in.pieces);
    if (!ok) limit_.NoCloud(Ns(in.stamp));
    if (!ok) continue;
    // hand the result to the publishing thread (copied: the pipeline overwrites its output buffers on the next set), so that the GPU
    // starts on the next set at once
    try {
      std::lock_guard<std::mutex> lock(pub_mutex_);
      if (pub_has_next_) {
        if (pub_next_.in.look) EndLook(pub_next_.in);                          // (not under stat_mutex_: it takes mutex_)
        std::lock_guard<std::mutex> slock(stat_mutex_);
        ++stat_.dropped;
      }
      pub_has_next_ = false;                                                   // (if the copy fails, a half new result must not go out)
      constexpr size_t n = F7Pipeline::kWinPixels / 4;
      pub_next_.in = in;
      pub_next_.tm = tm;
      pub_next_.q.resize(4 * n);
      pub_next_.state.resize(4 * n);
      pub_next_.trust.resize(4 * n);
      builders_->ForEach(4, [&](int k) {
        std::memcpy(&pub_next_.q[k * n], out.q + k * n, n * sizeof(float));
        std::memcpy(&pub_next_.state[k * n], out.state + k * n, n);
        std::memcpy(&pub_next_.trust[k * n], out.trust + k * n, n * sizeof(float));
      });
      pub_has_next_ = true;
    } catch (const std::exception& e) {   // no memory: this set is lost, the node is not
      RCLCPP_ERROR_THROTTLE(get_logger(), Steady(), 2000, "result: %s", e.what());
      if (in.look) EndLook(in);
      Lost(std::string("result: ") + e.what());
      limit_.NoCloud(Ns(in.stamp));
    }
    cv_pub_.notify_one();
  }
}

void DepthEstimation::PublishLoop() {
  Result cur;
  while (!stop_) {
    bool fresh = false;
    {
      std::unique_lock<std::mutex> lock(pub_mutex_);
      if (held_.empty())
        cv_pub_.wait(lock, [&] { return stop_ || pub_has_next_; });
      else                                                                     // a cloud waits for its pose: a new result, the pose or the end of the longest wait, whatever comes first
        cv_pub_.wait_until(lock, held_.front().since + std::chrono::nanoseconds(PoseWait::kLongest),
                           [&] { return stop_ || pub_has_next_ || !poses_.Misses(Ns(held_.front().in.stamp)); });
      if (stop_) return;
      fresh = pub_has_next_;
      if (fresh) std::swap(cur, pub_next_);
      pub_has_next_ = false;
    }
    try {
      const Busy busy(send_since_);
      SendHeld();
      if (fresh) Publish(cur.in, F7Pipeline::Output{cur.q.data(), cur.state.data(), cur.trust.data()}, cur.tm);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), Steady(), 2000, "publish: %s", e.what());
      Lost(std::string("publish: ") + e.what());
      if (fresh) limit_.NoCloud(Ns(cur.in.stamp));
    }
    if (cur.in.look) {                                                         // its cloud is out: over to the calibration alarm (exchanged, not copied)
      {
        std::lock_guard<std::mutex> lock(alarm_mutex_);
        std::swap(cur, alarm_next_);
        alarm_has_next_ = true;
      }
      cv_alarm_.notify_one();
      cur.in.look = false;
    }
  }
}

// The clouds go out whose pose has arrived, or that have waited long enough: the oldest first, and none before an older one
void DepthEstimation::SendHeld() {
  while (!held_.empty()) {
    const auto waited = Clock::now() - held_.front().since;
    const int64_t stamp = Ns(held_.front().in.stamp);
    const bool in_vain = poses_.Misses(stamp);
    if (in_vain && waited < std::chrono::nanoseconds(PoseWait::kLongest)) return;
    Held h = std::move(held_.front());
    held_.pop_front();
    holds_ = !held_.empty();
    pace_.Sent(SteadyNs(), h.tm.total_ms);
    pub_combined_->publish(h.cloud);
    Count(h.in, h.tm, h.points, h.post_ms);
    spare_.push_back(std::move(h.cloud));
    TellPoses(stamp, std::chrono::duration<double, std::milli>(waited).count(), in_vain);
  }
}

// Hears the poses of the clouds' frame. A thread of its own: the images do not wait for it, however many transforms there are
void DepthEstimation::PoseLoop() {
  pthread_setname_np(pthread_self(), "poses");                                 // (its processor time: top -H)
  try {
    rclcpp::WaitSet wait;
    wait.add_subscription(sub_poses_, {true, false, false});                    // (its messages only: nobody would clear its events)
    tf2_msgs::msg::TFMessage msg;
    rclcpp::MessageInfo info;
    while (!stop_) {
      if (wait.wait(std::chrono::milliseconds(100)).kind() != rclcpp::WaitResultKind::Ready) continue;
      while (!stop_ && sub_poses_->take(msg, info)) {
        bool heard = false;
        for (const auto& t : msg.transforms) {
          const auto& p = t.transform.translation;
          const auto& q = t.transform.rotation;
          // As tf2 takes them, so that the node has a pose exactly when the map builder has one (checked against tf2 of ROS 2 Humble): a name with one slash in front is the name
          // without it; a quaternion of any length is made one of length one; a pose with a number that is none is not taken
          std::string bare_child, bare_parent;
          const std::string& child = !t.child_frame_id.empty() && t.child_frame_id[0] == '/' ? (bare_child = t.child_frame_id.substr(1)) : t.child_frame_id;
          const std::string& parent = !t.header.frame_id.empty() && t.header.frame_id[0] == '/' ? (bare_parent = t.header.frame_id.substr(1)) : t.header.frame_id;
          const bool own = child == frame_id_;
          if (!own && !(map_cloud_ && IsOtherDrone(child))) continue;
          const double length2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
          if (!std::isfinite(p.x + p.y + p.z) || !std::isfinite(length2) || !(length2 > 1e-18)) continue;
          if (map_cloud_) {                                                     // for the cloud of the map's voxels: the poses themselves, of the map's frame only
            bool in_map;
            { std::lock_guard<std::mutex> lock(map_mutex_); in_map = parent == map_frame_; }
            if (in_map) {
              const double pos[3] = {p.x, p.y, p.z}, rot[4] = {q.x, q.y, q.z, q.w};
              if (!store_.Add(child, Ns(t.header.stamp), pos, rot) && own) continue;   // (a pose from the past: tf2 does not take it, so it is no pose for a cloud either)
            }
          }
          if (!own) continue;
          poses_.Heard(Ns(t.header.stamp), SteadyNs());
          heard = true;
        }
        if (heard && map_cloud_) {
          { std::lock_guard<std::mutex> lock(pose_mutex_); }                   // (the publishing thread has either seen this pose or is waiting from here on)
          cv_pose_.notify_all();
        }
        if (!heard || !holds_) continue;
        { std::lock_guard<std::mutex> lock(pub_mutex_); }                      // (the publishing thread has either seen this pose or is waiting from here on)
        cv_pub_.notify_one();
      }
    }
  } catch (const std::exception& e) {                                          // without poses no cloud waits
    if (rclcpp::ok()) RCLCPP_ERROR(get_logger(), "wait_for_pose: /tf cannot be read any more: %s. The clouds do not wait for a pose", e.what());
  }
}

// Is this frame another drone's? One of other_drones, or (auto) the cloud's own frame with another number
bool DepthEstimation::IsOtherDrone(const std::string& frame) const {
  if (frame == frame_id_) return false;
  std::lock_guard<std::mutex> lock(map_mutex_);
  if (!drones_auto_) return std::find(drone_frames_.begin(), drone_frames_.end(), frame) != drone_frames_.end();
  if (frame.size() <= drone_stem_.size() || frame.compare(0, drone_stem_.size(), drone_stem_) != 0) return false;
  return std::all_of(frame.begin() + static_cast<std::ptrdiff_t>(drone_stem_.size()), frame.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
}

// What the poses are like: into the log when it changes, at most every 5 s, and on /diagnostics once per second
void DepthEstimation::TellPoses(int64_t stamp, double waited_ms, bool in_vain) {
  using Poses = PoseWait::Poses;
  const Poses p = poses_.Judge(stamp, in_vain);
  if (p == Poses::kUnknown || (p == Poses::kThere && in_vain)) return;           // (poses come, but not in time for this cloud: no good sign yet, and no bad one)
  const auto t = Clock::now();
  const bool good = p == Poses::kThere, say = p != poses_said_ && t - poses_said_at_ > std::chrono::seconds(5);
  if (!say && t - poses_told_at_ < std::chrono::seconds(1)) return;
  const char* what = good                ? "the poses of '%s' come; the last cloud has waited %.0f ms for its own"
                     : p == Poses::kNone ? "NO POSE of '%s' has come on /tf since the start: does its source run, and is this very name its child_frame_id?"
                     : p == Poses::kOld  ? "THE NEWEST POSE of '%s' is %.1f s OLDER than the cloud: its source has stopped, or its stamps come from another clock."
                     : p == Poses::kLate ? "THE POSES of '%s' COME TOO LATE: most clouds have waited %.0f ms in vain."
                                         : "THE NEWEST POSE of '%s' is %.1f s NEWER than the cloud: its stamps come from another clock than those of the pictures.";
  char s[300];
  std::snprintf(s, sizeof s, what, frame_id_.c_str(), good || p == Poses::kLate ? waited_ms : std::fabs(poses_.Ahead(stamp)));
  std::string text = std::string("wait_for_pose: ") + s;
  if (!good) text += std::string(p == Poses::kLate ? "" : " The clouds do not wait for it.") + " A map builder throws clouds without a pose away";
  if (say) {
    if (good) RCLCPP_INFO(get_logger(), "%s", text.c_str());
    else RCLCPP_WARN(get_logger(), "%s", text.c_str());
    poses_said_ = p;
    poses_said_at_ = t;
  }
  poses_told_at_ = t;
  diagnostic_msgs::msg::DiagnosticArray msg;
  msg.header.stamp = now();
  msg.status.resize(1);
  msg.status[0].name = std::string(get_name()) + ": pose";
  msg.status[0].level = good ? diagnostic_msgs::msg::DiagnosticStatus::OK : diagnostic_msgs::msg::DiagnosticStatus::WARN;
  msg.status[0].message = text;
  pub_diagnostics_->publish(msg);
}

void DepthEstimation::Publish(const Prepared& in, const F7Pipeline::Output& all, const F7Timing& tm) {
  const auto t0 = Clock::now();
  std::array<float, 4> share{};
  const unsigned weak = covered_voxel_ > 0 ? covered_.Weak(all.state, all.trust, in.black, &share) : 0;
  const F7Pipeline::Output out{all.q, covered_.State(all.q, all.state, all.trust, in.black, weak, cloud_opt_.sure_rule), all.trust};   // without what the network makes of a picture that shows nothing
  // The four windows at the same time: their points and what has to be counted
  const bool want_safe = pub_safe_ && pub_safe_->get_subscription_count() > 0;
  std::array<F7Pipeline::Counts, 4> counts;
  std::array<size_t, 4> points{}, safe{};
  builders_->ForEach(4, [&](int k) {
    if (want_safe) safe_xyz_[k].resize(xyz_[k].size());
    counts[k] = F7Pipeline::Count(all, k, cloud_opt_.trust_min);   // all: a broken output is not to hide behind a pair that measures nothing
    points[k] = cloud_->Window(k, out, cloud_opt_, xyz_[k].data(), want_safe ? safe_xyz_[k].data() : nullptr, &safe[k]);
  });
  std::array<float*, 4> at{}, safe_at{};
  for (int k = 0; k < 4; ++k) { at[k] = xyz_[k].data(); safe_at[k] = want_safe ? safe_xyz_[k].data() : nullptr; }
  // The cloud for a map of voxels (map_cloud.hpp): with the pose of this set's stamp. It comes about 10 ms after its stamp, so it is there as a rule; else a short wait
  bool mapped = false;
  size_t map_points = 0;
  if (map_cloud_) {
    const int64_t stamp = Ns(in.stamp);
    MapPose pose;
    bool same_frame;
    { std::lock_guard<std::mutex> lock(map_mutex_); same_frame = frame_id_ == map_frame_; }
    if (same_frame) {                                                           // the cloud is in the map's own frame: no pose to look for
      for (int k = 0; k < 9; ++k) pose.R[k] = k % 4 == 0 ? 1.0 : 0.0;
      pose.t[0] = pose.t[1] = pose.t[2] = 0;
      mapped = true;
    } else {
      mapped = store_.At(frame_id_, stamp, &pose);
    }
    // With wait_for_pose (a pose source that is later than the cloud, e.g. an odometry with 10 poses per second) the cloud waits for its pose as long as it would be held
    // for the map builder: it is the same pose
    const double wait_ms = wait_for_pose_ ? std::max(map_wait_ms_, 1e-6 * static_cast<double>(PoseWait::kLongest)) : map_wait_ms_;
    if (!mapped && wait_ms > 0 && store_.Newest(frame_id_) != INT64_MIN && stamp - store_.Newest(frame_id_) < PoseWait::kFar) {
      std::unique_lock<std::mutex> lock(pose_mutex_);
      cv_pose_.wait_for(lock, std::chrono::microseconds(static_cast<int64_t>(1000 * wait_ms)), [&] { return stop_.load() || store_.Newest(frame_id_) >= stamp; });
      lock.unlock();
      mapped = store_.At(frame_id_, stamp, &pose);
    }
    if (!mapped && store_.Carried(frame_id_, stamp, kCarry, &pose)) {         // the pose is late (1 in 250 on a busy drone): carried on from the last two for 30 ms at most. A point 5 m
      mapped = true;                                                           // away is then off by 2 to 4 cm as a rule (four-drone flight of 18 December 2026), so the single points
      ++map_carried_;                                                          // stay alone in their voxels
    }
    if (mapped) {
      MapCloudOptions opt;
      { std::lock_guard<std::mutex> lock(map_mutex_); opt = map_opt_; }
      stops_xyz_.clear();
      cloud_->Split(at, &points, &stops_xyz_);
      if (in.black || weak) {                                                   // the keep points of these sides end rays as well and must not mark: one per voxel of the map like every stop
        const size_t before = stops_xyz_.size();
        stops_xyz_.resize(before + 3 * covered_.most());
        stops_xyz_.resize(before + 3 * covered_.Points(in.black, weak, stops_xyz_.data() + before, covered_.most()));
      }
      double zones[MapCloud::kMostZones][3];
      int n_zones = 0;
      drones_now_ = store_.Frames();
      const double seconds = 1e-9 * static_cast<double>(stamp), clock = now().seconds();
      for (const std::string& f : drones_now_) {
        if (same_frame) break;                                                  // (a cloud in the map's own frame: where the drone itself stands is not known, so there is no line of sight)
        if (n_zones >= static_cast<int>(MapCloud::kMostZones) || !IsOtherDrone(f) || !store_.Place(f, stamp, zones[n_zones])) continue;
        if (tracked_.Cut(f, seconds, clock)) ++n_zones;                         // (a drone that relative localisation does not track now stays in the cloud, as in the map builder)
        else ++map_untracked_;
      }
      MapCloud::Span span[4];
      size_t readings = 0;
      for (int k = 0; k < 4; ++k) { span[k] = {at[k], points[k]}; readings += points[k]; }
      if (map_xyz_.size() < 3 * (readings + stops_xyz_.size() / 3)) map_xyz_.resize(3 * (readings + stops_xyz_.size() / 3));
      MapCloud::Stats st;
      map_points = map_stage_.Run(span, 4, stops_xyz_.data(), stops_xyz_.size() / 3, pose, zones, n_zones, opt, map_xyz_.data(), &st);
      ++map_sorted_;
      map_places_ += static_cast<uint64_t>(n_zones);
      map_in_zone_ += st.in_zone;
      map_single_ += st.single;
    } else {
      // No pose for this cloud. While poses come (the newest one is less than 0.3 s from the cloud's stamp) this one cloud is LEFT OUT: its points that only end rays could not be put
      // one into a voxel, a map with small voxels would mark some of them, and such an obstacle in free air stays until other clouds have cleared it. The map misses one
      // update of 25 a second. Without poses at all the clouds go out as they did before (thinned in the drone's own frame), and Report() says so
      const int64_t newest = store_.Newest(frame_id_);
      const bool flowing = newest != INT64_MIN && std::llabs(stamp - newest) < kFlowing;
      if (verbose_ && newest != INT64_MIN)
        RCLCPP_INFO_THROTTLE(get_logger(), Steady(), 2000, "map_cloud: a cloud %s: %.0f ms after its pictures the newest pose of '%s' is %.0f ms %s than they are",
                             flowing ? "is left out" : "goes out unsorted", 1e-6 * static_cast<double>(now().nanoseconds() - stamp), frame_id_.c_str(),
                             1e-6 * static_cast<double>(std::llabs(stamp - newest)), newest < stamp ? "older" : "newer");
      if (flowing) {
        ++map_left_out_;
        Lost("the pose of '" + frame_id_ + "' for the stamp of the pictures does not come in time (map_cloud: such clouds are left out)");
        return;
      }
      ++map_unsorted_;
    }
  }
  if (!mapped) {
    cloud_->Thin(cloud_opt_, at, safe_at, &points, &safe);
    if (in.black || weak) {   // these sides get keep points (all in one call: where two of them overlap a voxel must not get twice as many), in the window of the first such camera
      int first = 0;
      while (!((in.black | weak) >> first & 1u)) ++first;
      points[first] += (covered_far_ ? covered_unsorted_ : covered_).Points(in.black, weak, xyz_[first].data() + 3 * points[first], CloudBuilder::kMost - points[first]);
    }
  }
  if (in.black) {
    std::string names;
    for (int k = 0; k < 4; ++k)
      if (in.black >> k & 1u) names += (names.empty() ? "cam" : ", cam") + std::to_string(k);
    RCLCPP_ERROR_THROTTLE(get_logger(), Steady(), 2000,
                          "A PICTURE THAT SHOWS NOTHING (%s): a covered lens or no light. The drone is BLIND on that side: the cloud holds no reading there, only points that keep a map "
                          "builder from clearing it (voxels of %.2f m, covered_camera_voxel)", names.c_str(), covered_voxel_);
  }
  if (weak) {
    std::string names;
    for (int p = 0; p < 4; ++p) {
      if (!(weak >> p & 1u)) continue;
      char s[64];
      std::snprintf(s, sizeof s, "%scam%d + cam%d %.1f %%", names.empty() ? "" : ", ", p, covered_.second(p), 100.0 * share[p]);
      names += s;
    }
    RCLCPP_ERROR_THROTTLE(get_logger(), Steady(), 2000,
                          "A CAMERA PAIR MEASURES NEXT TO NOTHING (trusted share of its pixels: %s): a fogged, dirty or covered lens, too little light, nothing but "
                          "blank walls, or a camera that was TURNED by a hit. Uncertain readings closer than 1 m are left out there and a map builder keeps what it knows of that side (voxels of %.2f m, "
                          "covered_camera_voxel); NEW OBSTACLES THERE MAY NOT BE SEEN", names.c_str(), covered_voxel_);
  }
  const double broken = F7Pipeline::BrokenShare(counts, tm);
  // No cloud is better than one that clears a map where nothing was measured. A sound output of the fast engine has no such number at all; the
  // standard form cannot tell them from the far sky next to an edge
  if (broken > (fast_ ? 0.0 : 0.02)) {
    RCLCPP_ERROR_THROTTLE(get_logger(), Steady(), 2000,
                          "THE NETWORK'S OUTPUT IS BROKEN: no numbers at %.2g %% of the pixels. This image set gives no cloud. Restart the node%s",
                          100.0 * broken, fast_ ? "; if it happens again, use network:=f8" : "; if it happens again, build the engine again");
    Lost("the network's output is broken");
    limit_.NoCloud(Ns(in.stamp));
    std::lock_guard<std::mutex> lock(stat_mutex_);
    ++stat_.bad;
    return;
  }
  const size_t total = mapped ? map_points : points[0] + points[1] + points[2] + points[3];
  // A map builder takes a direction without points for free space, so a camera that measures next to nothing has to be named
  std::string blind;
  for (int k = 0; k < 4; ++k) {
    // compared with the whole window: a body mask or a lens limit that leaves nothing of it has to be named as well
    const size_t n = static_cast<size_t>(f7::kWinH) * f7::kWinW, kept = static_cast<size_t>(counts[k].trusted);
    if (50 * kept >= n) continue;
    char s[64];
    std::snprintf(s, sizeof s, "%scam%d %.1f %%", blind.empty() ? "" : ", ", k, 100.0 * kept / n);
    blind += s;
  }
  if (!blind.empty())
    RCLCPP_WARN_THROTTLE(get_logger(), Steady(), 5000,
                         "HARDLY ANY DEPTH in a camera's window (trusted share of its pixels: %s; %zu points in the cloud): too dark or too bright, a covered or "
                         "defective camera, surfaces without any texture, or a wrong body mask. Directions without points are NOT known to be free",
                         blind.c_str(), total);
  // A cloud without a single point is never sent: a map builder takes every direction for free then and clears its whole map
  if (total == 0) {
    Lost("not one pixel of the four cameras gives a point: too dark, too bright, covered, or nothing nearer than range_max");
    limit_.NoCloud(Ns(in.stamp));
    std::lock_guard<std::mutex> lock(stat_mutex_);
    ++stat_.bad;
    return;
  }
  auto join = [&](const std::array<std::vector<float>, 4>& from, const std::array<size_t, 4>& n) {   // the windows' points one behind the other in cloud_msg_
    const std::array<size_t, 4> at = {0, n[0], n[0] + n[1], n[0] + n[1] + n[2]};
    FillCloud(cloud_msg_, in.stamp, frame_id_, at[3] + n[3]);
    builders_->ForEach(4, [&](int k) { if (n[k] > 0) std::memcpy(cloud_msg_.data.data() + 12 * at[k], from[k].data(), 12 * n[k]); });
  };
  if (want_safe) {
    join(safe_xyz_, safe);
    pub_safe_->publish(cloud_msg_);
  }
  if (pub_combined_) {
    if (mapped) {
      FillCloud(cloud_msg_, in.stamp, frame_id_, map_points);
      std::memcpy(cloud_msg_.data.data(), map_xyz_.data(), 12 * map_points);
    } else {
      join(xyz_, points);
    }
    if (wait_for_pose_) {
      held_.push_back({std::move(cloud_msg_), in, tm, total, MsSince(t0), Clock::now()});
      if (!spare_.empty()) {
        cloud_msg_ = std::move(spare_.back());
        spare_.pop_back();
      }
      holds_ = true;
      SendHeld();
    } else {
      pace_.Sent(SteadyNs(), tm.total_ms);
      pub_combined_->publish(cloud_msg_);
    }
  }
  if (publish_cameras_) {
    for (int k = 0; k < 4; ++k) {
      if (points[k] == 0 || pub_camera_[k]->get_subscription_count() == 0) continue;      // (no empty one here either)
      FillCloud(cloud_msg_, in.stamp, frame_id_, points[k]);
      std::memcpy(cloud_msg_.data.data(), xyz_[k].data(), 12 * points[k]);
      pub_camera_[k]->publish(cloud_msg_);
    }
  }
  ++frame_count_;
  if (pub_debug_ && frame_count_ % debug_every_ == 0 && pub_debug_->get_subscription_count() > 0) PublishDebug(in.stamp, out);
  if (!wait_for_pose_) Count(in, tm, total, MsSince(t0));
}

// A cloud is out: its times
void DepthEstimation::Count(const Prepared& in, const F7Timing& tm, size_t points, double post_ms) {
  const rclcpp::Time t_pub = now();
  const double latency = (t_pub - rclcpp::Time(in.stamp, get_clock()->get_clock_type())).seconds() * 1e3;
  const double internal = (t_pub - in.received).seconds() * 1e3;
  cloud_at_ = SteadyNs();
  std::lock_guard<std::mutex> lock(stat_mutex_);
  ++stat_.sets_out;
  stat_.points += points;
  stat_.prep_ms += in.prep_ms;
  stat_.gpu_ms += tm.total_ms;
  stat_.post_ms += post_ms;
  stat_.latency_ms += latency;
  stat_.internal_ms += internal;
  stat_.internal_max_ms = std::max(stat_.internal_max_ms, internal);
  stat_.latency_max_ms = std::max(stat_.latency_max_ms, latency);
}

void DepthEstimation::PublishDebug(const builtin_interfaces::msg::Time& stamp, const F7Pipeline::Output& out) {
  // top row: range of every measured pixel (near = bright, 0.4-25 m, log scale); bottom row: only the pixels that go into the cloud
  const int H = f7::kWinH, W = f7::kWinW;
  cv::Mat grey(2 * H, 4 * W, CV_8UC1), none(2 * H, 4 * W, CV_8UC1);
  const float l0 = std::log(0.4f), l1 = std::log(25.f);
  for (int k = 0; k < 4; ++k) {
    for (int r = 0; r < H; ++r) {
      const size_t base = (static_cast<size_t>(k) * H + r) * W;
      uint8_t* g0 = grey.ptr<uint8_t>(r) + k * W;
      uint8_t* g1 = grey.ptr<uint8_t>(H + r) + k * W;
      uint8_t* n0 = none.ptr<uint8_t>(r) + k * W;
      uint8_t* n1 = none.ptr<uint8_t>(H + r) + k * W;
      for (int c = 0; c < W; ++c) {
        const float q = out.q[base + c];
        const uint8_t st = out.state[base + c];
        const float range = static_cast<float>(f7::kK) / std::max(q, 1e-3f);
        const float lq = std::log(std::min(std::max(range, 0.4f), 25.f));
        const uint8_t v = static_cast<uint8_t>(255.f * (1.f - (lq - l0) / (l1 - l0)));
        const bool kept = st == 1 && out.trust[base + c] >= cloud_opt_.trust_min && range >= cloud_opt_.range_min && range <= cloud_opt_.range_max;
        g0[c] = v; n0[c] = st == 0 ? 255 : 0;
        g1[c] = v; n1[c] = kept ? 0 : 255;
      }
    }
  }
  cv::Mat colour;
  cv::applyColorMap(grey, colour, cv::COLORMAP_MAGMA);
  colour.setTo(cv::Scalar(90, 90, 90), none);
  auto msg = std::make_unique<sensor_msgs::msg::CompressedImage>();
  msg->header.stamp = stamp;
  msg->header.frame_id = frame_id_;
  msg->format = "jpeg";
  cv::imencode(".jpg", colour, msg->data, {cv::IMWRITE_JPEG_QUALITY, 80});
  pub_debug_->publish(std::move(msg));
}

// What ~/get_camera_info reports: the same cone for every camera window (camera_info_hfov_deg, _vfov_deg, _tilt_deg), or, with
// camera_info_vfov_deg 0, camera_info_cones cones worked out from the calibration and the body masks. A map builder clears the space inside the
// reported cones wherever the cloud has no point: a cone that reaches into directions no pair sees (behind the airframe, past the lens edge)
// erases obstacles. Without masks the airframe is not known: the fixed numbers then.
void DepthEstimation::SetView(const std::array<cv::Mat, 4>& keep) {
  view_.clear();
  if (info_vfov_deg_ == 0 && info_cones_ != 4 && info_cones_ != 8) throw std::runtime_error("camera_info_cones must be 4 or 8");
  view_auto_ = info_vfov_deg_ == 0 && !body_mask_dir_.empty();
  const double vfov_deg = info_vfov_deg_ != 0 ? info_vfov_deg_ : 100.0;
  if (info_vfov_deg_ == 0 && !view_auto_)
    RCLCPP_WARN(get_logger(), "Reported view (get_camera_info): camera_info_vfov_deg 0 needs the body masks (body_mask_dir), without them the view would reach behind the airframe. "
                "Reporting %.0f x %.0f deg, %+.0f deg above the horizontal, for every camera", info_hfov_deg_, vfov_deg, info_tilt_deg_);
  if (!view_auto_) {
    for (int k = 0; k < 4; ++k) {
      const CameraCalib& cam = rig_.cam[k];
      ViewCone c;
      c.index = k; c.azimuth = cam.azimuth; c.tilt_deg = info_tilt_deg_; c.hfov_deg = info_hfov_deg_; c.vfov_deg = vfov_deg;
      std::copy(std::begin(cam.C), std::end(cam.C), c.centre);
      view_.push_back(c);
    }
    return;
  }
  std::array<cv::Mat, 4> hold;
  std::array<const uint8_t*, 4> mask;
  for (int k = 0; k < 4; ++k) {
    hold[k] = keep[k].empty() || keep[k].isContinuous() ? keep[k] : keep[k].clone();
    mask[k] = hold[k].empty() ? nullptr : hold[k].data;
  }
  view_ = MeasuredView(rig_, mask, info_cones_);
  for (const ViewCone& c : view_)
    RCLCPP_INFO(get_logger(), "Reported view (get_camera_info) %d of %d: %.0f deg wide about azimuth %+.1f deg, from %+.1f to %+.1f deg above the horizontal", c.index + 1, info_cones_,
                c.hfov_deg, std::remainder(c.azimuth, 2 * f7::kPi) * 180 / f7::kPi, c.tilt_deg - c.vfov_deg / 2, c.tilt_deg + c.vfov_deg / 2);
  if (view_.size() < static_cast<size_t>(info_cones_))
    RCLCPP_ERROR(get_logger(), "Reported view: %zu of the %d cones are missing, no camera pair measures their middle: a map builder will not clear anything there (check the body masks)",
                 info_cones_ - view_.size(), info_cones_);
}

// ---------------------------------------------------------------------------------------------------- calibration alarm --
void DepthEstimation::SetUpAlarm(const std::array<cv::Mat, 4>& keep) {
  if (!alarm_) {
    RCLCPP_INFO(get_logger(), "Calibration alarm: off%s", gpu_pre_ ? "" : " (it needs gpu_preprocessing)");
    return;
  }
  CalibrationWatch::Options o;
  if (alarm_limit_ > 0) {
    o.map_limit_deg *= alarm_limit_ / o.limit_deg;                             // (all limits by the same factor)
    o.yaw_limit_deg *= alarm_limit_ / o.limit_deg;
    o.limit_deg = alarm_limit_;
  }
  o.window_s = std::max(o.window_s, 10 * alarm_period_);
  o.hold_s = std::max(o.hold_s, 6.5 * alarm_period_);
  calib_watch_ = std::make_unique<CalibrationWatch>(rig_, keep, o);
  if (alarm_map_.empty()) {
    const size_t dot = calibration_file_.rfind(".yaml");
    alarm_map_ = calibration_file_.substr(0, dot != std::string::npos && dot + 5 == calibration_file_.size() ? dot : std::string::npos) + ".row_map.yaml";
  }
  std::string with = "no row map (" + alarm_map_ + ")";
  if (alarm_write_map_) {
    with = "a new row map is made on this flight: " + alarm_map_;
  } else if (std::ifstream(alarm_map_).good()) {
    RowMap map;
    std::string why = map.Load(alarm_map_);
    if (why.empty()) why = calib_watch_->UseMap(map);
    if (why.empty())
      with = "with the row map " + alarm_map_;
    else
      RCLCPP_WARN(get_logger(), "Calibration alarm: the row map %s is not used: %s. The alarm works without it; make a new one (docs/calibration_and_masks.md)", alarm_map_.c_str(), why.c_str());
  }
  RCLCPP_INFO(get_logger(), "Calibration alarm: on, looks every %.1f s, warns from a row shift of %.3f deg on; %s", alarm_period_, o.limit_deg, with.c_str());
}

// The alarm is done with this set: its images go back, the next look may come
void DepthEstimation::EndLook(const Prepared& in) {
  GiveBack(in.pieces);
  alarm_busy_ = false;
}

void DepthEstimation::AlarmLoop() {
  const auto id = static_cast<id_t>(syscall(SYS_gettid));
  setpriority(PRIO_PROCESS, id, getpriority(PRIO_PROCESS, id) + 10);           // behind every other thread of the node
  pthread_setname_np(pthread_self(), "calib_alarm");                           // (its processor time: top -H)
  Result job;
  for (Result* r : {&job, &alarm_next_}) {
    std::lock_guard<std::mutex> lock(alarm_mutex_);
    r->q.resize(F7Pipeline::kWinPixels);
    r->state.resize(F7Pipeline::kWinPixels);
    r->trust.resize(F7Pipeline::kWinPixels);
  }
  while (true) {
    {
      std::unique_lock<std::mutex> lock(alarm_mutex_);
      cv_alarm_.wait(lock, [&] { return stop_ || alarm_has_next_; });
      if (stop_) return;
      std::swap(job, alarm_next_);
      alarm_has_next_ = false;
    }
    const double time = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
    try {
      calib_watch_->Take(job.in.pieces, pipe_->image_channels(), job.q.data(), job.state.data(), job.trust.data(), time);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), Steady(), 60000, "calibration alarm: %s", e.what());
    }
    EndLook(job.in);
    try {
      calib_watch_->Compare();
      const CalibrationWatch::Verdict v = calib_watch_->Judge();
      Tell(v, time);
      if (alarm_write_map_) WriteRowMap(v);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), Steady(), 60000, "calibration alarm: %s", e.what());
    }
  }
}

// Collects the matches of this flight and writes their row map every 30 looks, from 60 looks on
void DepthEstimation::WriteRowMap(const CalibrationWatch::Verdict& v) {
  const auto& all = calib_watch_->matches();
  const int n = calib_watch_->counts().matched;
  if (n == 0) return;
  map_matches_.insert(map_matches_.end(), all.end() - n, all.end());
  if (++map_looks_ < 60 || map_looks_ % 30 != 0 || map_looks_ > 1800 || map_matches_.size() < 3000) return;
  if (alarm_rang_ || v.alarm || !v.judged) {                                   // a map made with a wrong file would call it right from then on
    RCLCPP_WARN(get_logger(), "Calibration alarm: NO row map is written: %s", alarm_rang_ || v.alarm ? "looks of this flight say that the calibration file does not fit the cameras" : "too few matches just now");
    return;
  }
  const std::string wrong = calib_watch_->MakeMap(map_matches_).Save(alarm_map_, calibration_file_);
  if (wrong.empty())
    RCLCPP_INFO(get_logger(), "Calibration alarm: row map written from %zu matches in %d picture sets: %s. It is used from the next start on", map_matches_.size(), map_looks_, alarm_map_.c_str());
  else
    RCLCPP_ERROR(get_logger(), "Calibration alarm: the row map is not written: %s", wrong.c_str());
}

// The verdict of a look: on /diagnostics every time. In the log when several seconds of looks say that the file does not fit (repeated every 10 s), and once when they say that it does
void DepthEstimation::Tell(const CalibrationWatch::Verdict& v, double time) {
  using Says = CalibrationWatch::Says;
  const Says says = calib_watch_->Settle(v, time);
  const bool wrong = says == Says::kDoesNotFit, settled = says == Says::kFits && v.judged && !v.alarm;
  alarm_rang_ |= wrong;
  const CalibrationWatch::Fit& f = v.fit();
  char where[96] = "", what[160];
  if (v.alarm && f.clear()) std::snprintf(where, sizeof where, " Most likely cam%d has been turned, by about %.1f deg.", f.camera, f.turn_deg);
  const bool by_map = v.with_map && v.map.shift_deg >= v.map_limit_deg;
  if (v.alarm && !v.by_rows)
    std::snprintf(what, sizeof what, "The distances from neighbouring camera pairs contradict each other: %.2f deg, limit %.2f", v.both.shift_deg, v.yaw_limit_deg);
  else
    std::snprintf(what, sizeof what, "Rows shifted by %.3f deg, limit %.3f", by_map ? v.map.shift_deg : v.plain.shift_deg, by_map ? v.map_limit_deg : v.limit_deg);
  std::string open, who = "a camera is";                                       // pairs that say nothing: covered, dark, without texture, or off by more than the search reaches (about 3 deg)
  for (int p = 0; p < 4 && v.judged; ++p) {
    if (v.plain.agree[p] > 0) continue;
    open += (open.empty() ? "" : ", ") + ("cam" + std::to_string(p) + " with cam" + std::to_string((p + 1) % 4));
    if (v.plain.agree[(p + 1) % 4] == 0) who = "cam" + std::to_string((p + 1) % 4) + " is";      // (the camera of both pairs)
  }
  // The others fit, but this is no good sign: a camera that was turned a lot looks just like a covered one. So it is never said in the words of the good line
  const bool part = settled && !open.empty();
  // The good line: all four pairs have been compared, without an alarm, for as long as Settle() asks for (a pair that has just come back does not count after one look)
  const CalibrationWatch::Options& o = calib_watch_->options();
  if (!v.judged || v.alarm || !open.empty()) alarm_whole_since_ = -1;
  else if (alarm_whole_since_ < 0) alarm_whole_since_ = time;
  const bool good = settled && open.empty() && time - alarm_whole_since_ >= o.hold_s;
  std::string fits = "The calibration file fits the cameras";
  if (part)
    fits = "ONLY PARTLY CHECKED: nothing to compare for " + open + ": " + who + " covered, in the dark, in front of a blank wall, or TURNED BY MORE THAN 3 DEGREES against the calibration file";
  else if (!v.with_shared)
    fits += " as far as their rows tell it (too few places that three cameras see: a camera turned about its vertical axis would not be noticed)";
  const int sure = good ? 1 + v.with_shared : 0;
  // (the right file without the lens terms that belong to it: the distances of our drones change by 7 - 17 %, and the alarm rings)
  const std::string lens = lens_terms_file_.empty() ? " No lens terms are used: if this calibration came with a file of them (flight_stiffness.env, lens_terms.env), put it beside the calibration file first."
                                                    : " Do the lens terms " + lens_terms_file_ + " belong to this calibration? (An old entry lens_terms_file in the settings of the drone wins over the file beside the calibration.)";
  verdicts_ += v.judged;
  alarms_ += v.alarm;
  if (wrong && v.alarm)
    RCLCPP_WARN_THROTTLE(get_logger(), Steady(), 10000,
                         "THE CALIBRATION FILE DOES NOT FIT THE CAMERAS ANY MORE: distances can be wrong by 10 %% and more, although the network trusts them.%s Land, check the cameras and "
                         "make a new calibration file (docs/calibration_and_masks.md).%s %s; %d of %d looks so far; %s", where, lens.c_str(), what, alarms_, verdicts_, calibration_file_.c_str());
  else if (part)                                                               // (at any time: in 19 flights with right files not one look was a partial one)
    RCLCPP_WARN_THROTTLE(get_logger(), Steady(), 30000, "Calibration alarm: %s. On the ground: do not take off before the good line has come; in flight: land, unless darkness or a blank wall explains it (docs/calibration_and_masks.md). %s; %d matches", fits.c_str(), what, v.matches);
  else if (good && sure > alarm_said_)
    RCLCPP_INFO(get_logger(), "Calibration alarm: %s%s (%s; %d matches)", fits.c_str(), alarm_rang_ ? " again" : "", what, v.matches);
  alarm_said_ = wrong || part ? 0 : std::max(alarm_said_, sure);               // (after a warning the good line comes again)
  // The pilot waits for "fits" before the flight: when there is nothing to judge by, he has to know that as well
  if (alarm_start_ < 0) alarm_start_ = time;
  const bool nothing = says == Says::kNothing && time - alarm_start_ >= 3 * o.window_s;
  if (nothing)
    RCLCPP_WARN_THROTTLE(get_logger(), Steady(), 60000,
                         "Calibration alarm: the calibration file could NOT be checked since the start (%d matches between neighbouring cameras in the last %.0f s; %d from at least two pairs "
                         "of cameras are needed): dark, blank or covered pictures, are two camera topics exchanged, or is it the file of ANOTHER DRONE?%s Do not take off (docs/calibration_and_masks.md)", v.matches, o.window_s, o.min_matches,
                         verdicts_ > 0 ? " The looks so far contradict each other: a camera may be TURNED." : "");

  using diagnostic_msgs::msg::DiagnosticStatus;
  diagnostic_msgs::msg::DiagnosticArray msg;
  msg.header.stamp = now();
  msg.status.resize(1);
  DiagnosticStatus& s = msg.status[0];
  s.name = std::string(get_name()) + ": calibration";
  s.level = wrong || part || nothing ? DiagnosticStatus::WARN : DiagnosticStatus::OK;
  s.message = wrong ? std::string("The calibration file does not fit the cameras any more: make a new one.") + where + lens
              : good || part ? fits
              : v.judged ? "Not judged yet: the looks of several seconds have to agree first"
                         : "Not judged: too few matches between the cameras in the last seconds (just started, dark, blank or covered pictures, two camera topics exchanged, or the file of another drone)";
  auto add = [&](const char* key, const std::string& value) {
    s.values.emplace_back();
    s.values.back().key = key;
    s.values.back().value = value;
  };
  auto deg = [](double x) { char t[24]; std::snprintf(t, sizeof t, "%.4f", x); return std::string(t); };
  add("judged", v.judged ? "true" : "false");
  add("matches", std::to_string(v.matches));
  add("picture_sets", std::to_string(v.sets));
  if (v.judged) {
    add("matches_that_agree_cam01_cam12_cam23_cam30", std::to_string(v.plain.agree[0]) + " " + std::to_string(v.plain.agree[1]) + " " + std::to_string(v.plain.agree[2]) + " " + std::to_string(v.plain.agree[3]));
    add("row_shift_deg", deg(v.plain.shift_deg));
    add("row_shift_limit_deg", deg(v.limit_deg));
    if (v.with_map) {
      add("row_shift_against_map_deg", deg(v.map.shift_deg));
      add("row_shift_against_map_limit_deg", deg(v.map_limit_deg));
    }
    add("row_difference_median_deg", deg(v.plain.rows_deg));
    add("places_seen_by_three_cameras", std::to_string(v.shared));
    if (v.with_shared) {
      add("distance_shift_deg", deg(v.both.shift_deg));
      add("distance_shift_limit_deg", deg(v.yaw_limit_deg));
    }
    add("camera_that_explains_most", "cam" + std::to_string(f.camera));
    add("its_turn_deg", deg(f.turn_deg));
    add("its_share", deg(f.share));
    add("share_of_the_next", deg(f.next));
  }
  add("looks_judged", std::to_string(verdicts_));
  add("looks_with_alarm", std::to_string(alarms_));
  add("calibration_file", calibration_file_);
  pub_diagnostics_->publish(msg);
}

void DepthEstimation::OnCameraInfo(const std::shared_ptr<depth_estimation_ros2::srv::GetCameraInfo::Request>,
                                   std::shared_ptr<depth_estimation_ros2::srv::GetCameraInfo::Response> res) {
  // One entry per camera window (or per cone of SetView()): where it sits in the point-cloud frame and the cone in which the node measures
  // depth. Axes as for a pinhole camera: z along the centre of the cone, x to the right, y down.
  for (const ViewCone& c : view_) {
    const double tilt = c.tilt_deg * f7::kPi / 180;
    const double ca = std::cos(c.azimuth), sa = std::sin(c.azimuth), ct = std::cos(tilt), st = std::sin(tilt);
    const double z[3] = {ct * ca, ct * sa, st};
    const double x[3] = {sa, -ca, 0.0};
    const double y[3] = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
    const double R[3][3] = {{x[0], y[0], z[0]}, {x[1], y[1], z[1]}, {x[2], y[2], z[2]}};
    double qw, qx, qy, qz;
    const double tr = R[0][0] + R[1][1] + R[2][2];
    if (tr > 0) {
      const double s = std::sqrt(tr + 1.0) * 2;
      qw = 0.25 * s; qx = (R[2][1] - R[1][2]) / s; qy = (R[0][2] - R[2][0]) / s; qz = (R[1][0] - R[0][1]) / s;
    } else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
      const double s = std::sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2;
      qw = (R[2][1] - R[1][2]) / s; qx = 0.25 * s; qy = (R[0][1] + R[1][0]) / s; qz = (R[0][2] + R[2][0]) / s;
    } else if (R[1][1] > R[2][2]) {
      const double s = std::sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2;
      qw = (R[0][2] - R[2][0]) / s; qx = (R[0][1] + R[1][0]) / s; qy = 0.25 * s; qz = (R[1][2] + R[2][1]) / s;
    } else {
      const double s = std::sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2;
      qw = (R[1][0] - R[0][1]) / s; qx = (R[0][2] + R[2][0]) / s; qy = (R[1][2] + R[2][1]) / s; qz = 0.25 * s;
    }
    depth_estimation_ros2::msg::CameraInfo info;
    info.camera_id = (view_auto_ ? "view_" : "window_cam_") + std::to_string(c.index);
    info.pose.position.x = c.centre[0]; info.pose.position.y = c.centre[1]; info.pose.position.z = c.centre[2];
    info.pose.orientation.w = qw; info.pose.orientation.x = qx; info.pose.orientation.y = qy; info.pose.orientation.z = qz;
    info.hfov_radians = c.hfov_deg * f7::kPi / 180;
    info.vfov_radians = c.vfov_deg * f7::kPi / 180;
    res->cameras.push_back(info);
  }
}

// What max_rate means for the reader of the clouds, and how many the network could do: timed here (a tenth of a second), before the first images are worked on
void DepthEstimation::SayRate() {
  if (max_rate_ <= 0 && !f9_) {
    RCLCPP_INFO(get_logger(), "max_rate 0: a cloud for every image set that the network can work on, the newest one first");
    return;
  }
  if (max_rate_ <= 0 || max_rate_ > 15) {
    RCLCPP_WARN(get_logger(), "max_rate %.4g: more than 15 clouds per second WHATEVER THE MAP BUILDER DOES. When it is slower than that, its map falls behind by the length of its queue. Go back to 15: with a "
                "map builder that is cured (docs/map_builder.md) and keeps up, max_rate_auto makes every image set a cloud all the same (README \"Before you fly\")", max_rate_);
    return;
  }
  if (listen_)
    RCLCPP_INFO(get_logger(), "max_rate %.4g: at most so many clouds per second, evenly spaced, until the map builder has said that its fault is cured and shown that it keeps up with one for every image set (max_rate_auto); "
                "the network could do %.0f (README \"Before you fly\")", max_rate_, could_);
  else if (could_ > max_rate_)
    RCLCPP_INFO(get_logger(), "max_rate %.4g: at most so many clouds per second, evenly spaced; the network could do %.0f, and max_rate_auto: true would let it do so while a cured map builder keeps up "
                "(README \"Before you fly\")", max_rate_, could_);
  else
    RCLCPP_INFO(get_logger(), "max_rate %.4g is no limit here: the network does %.1f image sets per second", max_rate_, could_);
}

bool DepthEstimation::Wants(int64_t stamp) const { return pace_.Takes(SteadyNs(), stamp) || limit_.Wants(stamp); }

// Once per second: which node reads the clouds and publishes maps? Its maps are listened to, for WatchMaps() and for max_rate_auto. What follows from them goes to /diagnostics and, when it
// changes, into the log
void DepthEstimation::Listen() {
  const std::string type = kMapType;
  std::string topic;
  std::optional<rclcpp::TopicEndpointInfo> mine;
  bool several = false, twins = false, still = false;                                          // (two map builders, on two topics or on one: the slower one would fall behind; the one that has been heard is there)
  const auto readers = get_subscriptions_info_by_topic(pub_combined_->get_topic_name());       // (a recorder or a viewer among them publishes no maps)
  for (const auto& [name, types] : get_topic_names_and_types()) {
    if (std::find(types.begin(), types.end(), type) == types.end()) continue;
    for (const auto& p : get_publishers_info_by_topic(name)) {                                 // (the maps of other drones: their builders do not read these clouds)
      if (std::none_of(readers.begin(), readers.end(), [&p](const auto& r) { return SameNode(p, r); })) continue;
      if (mine) (name == topic ? twins : several) |= !SameNode(p, *mine);
      const bool heard = name == map_topic_ && p.endpoint_gid() == map_gid_;
      still |= heard;
      if (mine && !heard) continue;
      mine = p;                                                                                // (the one that has been heard stays the one, so that WatchMaps() goes on)
      topic = name;
    }
  }
  if (!still && !map_topic_.empty() && !topic.empty() && topic != map_topic_)
    RCLCPP_WARN(get_logger(), "The maps on %s have ended. From now on those of another map builder are heard, on %s: does the planner read them?", map_topic_.c_str(), topic.c_str());
  if (topic != map_topic_ || (!topic.empty() && mine->endpoint_gid() != map_gid_)) {
    sub_map_.reset();
    ask_.reset();
    ask_map_.reset();
    map_said_ = 0;
    {                                                                          // what the map builder before had said about its drones and its map counts no longer
      std::lock_guard<std::mutex> lock(map_mutex_);
      ++drones_gen_;
      drones_said_ = asked_drones_ = swarm_known_ = range_said_ = 0;
      drones_applied_ = false;
      swarm_said_.clear();
      builder_frame_.clear();
      if (drones_ask_) drone_frames_.clear();                                  // (no drone is taken out until the new one has said which)
      if (gated_ask_) tracked_.Set({}, tracked_timeout_);
    }
    cured_ = -1;
    pace_.Nobody();
    map_topic_ = topic;
    if (mine) {
      map_builder_ = (mine->node_namespace() == "/" ? "" : mine->node_namespace()) + "/" + mine->node_name();
      map_gid_ = mine->endpoint_gid();
    }
    if (!topic.empty()) {
      found_at_ = SteadyNs();
      rclcpp::SubscriptionOptions o;
      o.callback_group = listen_group_;
      // (the questions first: they need no type of the maps, and the next line throws where that type is not installed)
      ask_ = create_client<rcl_interfaces::srv::ListParameters>(map_builder_ + "/list_parameters", rmw_qos_profile_services_default, listen_group_);
      if (map_cloud_) ask_map_ = create_client<rcl_interfaces::srv::GetParameters>(map_builder_ + "/get_parameters", rmw_qos_profile_services_default, listen_group_);
      sub_map_ = create_generic_subscription(topic, type, rclcpp::QoS(10).reliability(mine->qos_profile().reliability()), [this](std::shared_ptr<rclcpp::SerializedMessage>) {
        const int64_t t = SteadyNs();
        const double gap = 1e-9 * static_cast<double>(t - map_at_);
        if (map_at_ != 0 && gap < 5) map_every_ += 0.1 * (gap - map_every_);
        map_at_ = t;
        pace_.Map(t);
      }, o);
    }
  }
  if ((several || twins) && cured_ >= 0) {                                                     // Two of them, or one that ended without a word (it stays in the lists for 20 s) and the one that was started after it:
    cured_ = -1;                                                                               // not more than max_rate until only one is left, and that one is asked then
    pace_.Nobody();
  }
  // The map builder of the fleet has a fault that can end it in flight (docs/map_builder.md). It comes with the clouds: twice as often with twice as many. The patch that cures it lets it say so,
  // with a parameter of this name, and an update of the drone that takes the patch away takes the name away as well
  if (ask_ && !several && !twins && cured_ < 0 && SteadyNs() - asked_at_ > 3000000000 && ask_->service_is_ready()) {
    asked_at_ = SteadyNs();
    ask_->prune_requests_older_than(std::chrono::system_clock::now() - std::chrono::seconds(60));   // (a late answer is as good as an early one)
    auto request = std::make_shared<rcl_interfaces::srv::ListParameters::Request>();
    request->prefixes = {"border_fault_cured"};
    ask_->async_send_request(request, [this](rclcpp::Client<rcl_interfaces::srv::ListParameters>::SharedFuture answer) {
      cured_ = answer.get()->result.names.empty() ? 0 : 1;
      if (listen_ && cured_ == 1) pace_.Allow();
    });
  }
  AskMap();
  const MapPace::State s = pace_.Now();
  const int state = several ? 1 : topic.empty() ? (map_builder_.empty() ? 0 : 2) : !sub_map_ ? 0 : cured_ == 0 ? 7 : !listen_ || cured_ < 0 ? 0 : s.every ? 3 : s.why == MapPace::Why::kSlow ? 4
                  : s.why == MapPace::Why::kNotEach ? 5 : s.why == MapPace::Why::kNetwork && s.work_ms > s.most_ms ? 6 : 0;
  char what[400] = "";
  if (listen_ && state == 0) std::snprintf(what, sizeof what, sub_map_ && cured_ < 0 ? "it has not said yet whether its fault is cured (docs/map_builder.md)" : "not judged yet");
  if (twins) std::snprintf(what, sizeof what, "two of them send their maps on this topic, or one that has ended is still in the lists of ROS (for up to 20 s)");
  if (topic.empty()) std::snprintf(what, sizeof what, "none found: no program reads these clouds and publishes maps (%s)", type.c_str());
  if (!topic.empty() && !sub_map_) std::snprintf(what, sizeof what, "its maps cannot be read here");   // (a warning has said why)
  if (state == 1) std::snprintf(what, sizeof what, "a second one reads the clouds, and the slower one would fall behind");
  if (state == 2) std::snprintf(what, sizeof what, "it is gone");
  if (state == 3 && s.gap_ms > s.period_ms)
    std::snprintf(what, sizeof what, "it keeps up, %.0f ms per cloud (at most %.0f): AS MANY IMAGE SETS GIVE A CLOUD AS THE NETWORK CAN DO (%.0f ms per set, the cameras send one every %.0f ms)", s.cloud_ms,
                  MapPace::kStay * s.gap_ms, s.work_ms, s.period_ms);
  else if (state == 3)
    std::snprintf(what, sizeof what, "it keeps up, %.0f ms per cloud (at most %.0f): EVERY IMAGE SET GIVES A CLOUD, %.1f per second", s.cloud_ms, MapPace::kStay * s.gap_ms, 1000 / s.period_ms);
  if (state == 4) std::snprintf(what, sizeof what, "%.0f ms per cloud; for a cloud from every image set it has to stay at %.0f or less for some seconds", s.cloud_ms, MapPace::kBegin * s.gap_ms);
  if (state == 5) std::snprintf(what, sizeof what, "not every cloud gets one map before the next cloud goes out (it takes longer, has no pose, or has a clock of its own)");
  if (state == 6) std::snprintf(what, sizeof what, "the network needs %.0f ms per image set here, for %s it has to be %.0f or less", s.work_ms, f10_ ? "more clouds" : "a cloud from every set", s.most_ms);
  if (state == 7)
    std::snprintf(what, sizeof what, "IT CAN END IN FLIGHT, and the planner would fly on with the last map: it does not say that this fault of it is cured (put docs/map_builder_faults.patch into it, docs/map_builder.md). "
                  "The fault comes with the clouds%s", listen_ ? ": once it is cured, every image set gives one while the map builder keeps up" : ", the more of them the sooner");
  std::string text = "Map builder" + (map_builder_.empty() ? "" : " " + map_builder_) + (*what ? ": " : "") + what;
  std::snprintf(what, sizeof what, ". At most %.4g clouds per second (max_rate)", max_rate_);
  if (state != 3 && listen_) text += what;
  const int say = state == 7 ? 7 : std::min(state, 4);                                         // (why it is not every set may change with every look: only /diagnostics follows that)
  if (say != 0 && say != listen_said_ && Clock::now() - listen_said_at_ > std::chrono::seconds(5)) {
    if (say == 7) RCLCPP_WARN(get_logger(), "%s", text.c_str());
    else RCLCPP_INFO(get_logger(), "%s", text.c_str());
    listen_said_ = say;
    listen_said_at_ = Clock::now();
  }
  diagnostic_msgs::msg::DiagnosticArray msg;
  msg.header.stamp = now();
  msg.status.resize(1);
  msg.status[0].name = std::string(get_name()) + ": map builder";
  msg.status[0].level = no_map_kind_ > 1 ? diagnostic_msgs::msg::DiagnosticStatus::ERROR
                        : state == 7 || state == 1 || twins || !sub_map_ ? diagnostic_msgs::msg::DiagnosticStatus::WARN : diagnostic_msgs::msg::DiagnosticStatus::OK;   // (no map, or nobody listens)
  msg.status[0].message = no_map_kind_ > 1 || (no_map_kind_ == 1 && topic.empty()) ? no_map_ : text;   // (once a map builder is there, what is known of it)
  pub_diagnostics_->publish(msg);
}

// The map builder is asked for its voxels (voxel_size, min_points_per_voxel), its frame (world_frame) and the size of its map (voxel_grid_range): the cloud is sorted into them
// (map_cloud.hpp). Until it has answered, and when it has other names for them, the node's own map_voxel_size, map_min_points, map_frame, map_half_xy and map_half_z count.
// (Each question apart: a map builder answers nothing at all when it does not know one of the names asked for. All of this runs in listen_group_, one call at a time.)
void DepthEstimation::AskMap() {
  if (!map_cloud_ || !ask_map_ || !ask_map_->service_is_ready()) return;
  AskDrones();
  using rcl_interfaces::msg::ParameterType;
  using Future = rclcpp::Client<rcl_interfaces::srv::GetParameters>::SharedFuture;
  const std::string who = map_builder_;
  const int64_t t = SteadyNs();
  if (range_said_ == 0 && t - range_asked_at_ >= 3000000000) {
    range_asked_at_ = t;
    auto request = std::make_shared<rcl_interfaces::srv::GetParameters::Request>();
    request->names = {"voxel_grid_range"};
    ask_map_->async_send_request(request, [this, who](Future answer) {
      const auto& v = answer.get()->values;
      std::lock_guard<std::mutex> lock(map_mutex_);
      if (v.size() != 1 || v[0].type != ParameterType::PARAMETER_DOUBLE_ARRAY || v[0].double_array_value.size() != 3) {
        range_said_ = 2;                                                       // it has no such size: the node's own numbers
        return;
      }
      const auto& r = v[0].double_array_value;
      if (!(r[0] > 0 && r[1] > 0 && r[2] > 0)) { range_said_ = 2; return; }
      range_said_ = 1;
      // half the map and 0.3 m more: the map's edges lie on whole voxels around the drone
      double xy = 0.5 * std::max(r[0], r[1]) + 0.3, z = 0.5 * r[2] + 0.3;
      const bool larger = xy > 12 || z > 6;
      xy = std::min(12.0, std::max(1.0, xy));
      z = std::min(6.0, std::max(0.5, z));
      if (std::fabs(xy - map_opt_.half_xy) < 0.05 && std::fabs(z - map_opt_.half_z) < 0.05) return;
      map_opt_.half_xy = xy;
      map_opt_.half_z = z;
      const bool cut = MapCloud::Fit(&map_opt_);
      xy = map_opt_.half_xy;
      z = map_opt_.half_z;
      if (larger || cut)
        RCLCPP_WARN(get_logger(), "map_cloud: the map of %s is %.0f x %.0f x %.0f m, more than this node sorts (%.1f m to the sides, %.1f m up and down). Beyond that the points that only end "
                    "rays are thinned in the drone's own frame, and a map with small voxels marks some of them", who.c_str(), r[0], r[1], r[2], xy, z);
      else
        RCLCPP_INFO(get_logger(), "map_cloud: the map of %s is %.0f x %.0f x %.0f m: the cloud is sorted up to %.1f m to the sides and %.1f m up and down (map_half_xy, map_half_z)", who.c_str(),
                    r[0], r[1], r[2], xy, z);
    });
  }
  if (map_said_ != 0 || t - map_asked_at_ < 3000000000) return;
  map_asked_at_ = t;
  ask_map_->prune_requests_older_than(std::chrono::system_clock::now() - std::chrono::seconds(60));
  auto request = std::make_shared<rcl_interfaces::srv::GetParameters::Request>();
  request->names = {"voxel_size", "min_points_per_voxel", "world_frame"};
  ask_map_->async_send_request(request, [this, who](Future answer) {
    const auto& v = answer.get()->values;
    const bool size = v.size() == 3 && v[0].type == ParameterType::PARAMETER_DOUBLE && v[0].double_value >= 0.02 && v[0].double_value <= 1;
    const bool count = v.size() == 3 && v[1].type == ParameterType::PARAMETER_INTEGER && v[1].integer_value >= 1 && v[1].integer_value <= 255;
    const bool frame = v.size() == 3 && v[2].type == ParameterType::PARAMETER_STRING && !v[2].string_value.empty();
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (!size || !count) {
      map_said_ = 2;
      RCLCPP_WARN(get_logger(), "map_cloud: the map builder %s does not say its voxel_size and min_points_per_voxel. The cloud is sorted into voxels of %.2f m with %d points for an obstacle "
                  "(map_voxel_size, map_min_points): set them to the map builder's values", who.c_str(), map_opt_.voxel, map_opt_.min_points);
      return;
    }
    const bool other = std::fabs(v[0].double_value - map_opt_.voxel) > 1e-6 || v[1].integer_value != map_opt_.min_points || (frame && v[2].string_value != map_frame_);
    map_opt_.voxel = v[0].double_value;
    map_opt_.min_points = static_cast<int>(v[1].integer_value);
    if (frame) map_frame_ = v[2].string_value;
    map_said_ = 1;
    if (MapCloud::Fit(&map_opt_))
      RCLCPP_WARN(get_logger(), "map_cloud: so many voxels of %.2f m cannot be sorted: only %.1f m to the sides and %.1f m up and down are", map_opt_.voxel, map_opt_.half_xy, map_opt_.half_z);
    if (other)
      RCLCPP_WARN(get_logger(), "map_cloud: the map builder %s has voxels of %.2f m, %d points for an obstacle, frame '%s': the cloud is sorted into THESE from now on. Put them into "
                  "map_voxel_size, map_min_points and map_frame, so that the first clouds fit as well (the keep points of a covered camera stay at the pitch of the start)", who.c_str(),
                  map_opt_.voxel, map_opt_.min_points, map_frame_.c_str());
    else
      RCLCPP_INFO(get_logger(), "map_cloud: the map builder %s has voxels of %.2f m, %d points for an obstacle, frame '%s': as set here", who.c_str(), map_opt_.voxel, map_opt_.min_points,
                  map_frame_.c_str());
    if (map_opt_.min_points < 2)
      RCLCPP_WARN(get_logger(), "map_cloud: the map builder %s takes ONE point in a voxel for an obstacle (min_points_per_voxel): it marks every point that shall only end its rays, and no "
                  "sorting helps. Set it to 2 or more", who.c_str());
  });
}

// The map builder is asked which drones it cuts out of the cloud (swarm_frames, without its own agent_frame), and which of them only while relative localisation tracks them
// (gated_frames, announced on tracked_topic): the node takes the same drones out, by the same rule (tracked_drones.hpp), and no other one: a reading in a zone cannot mark any more,
// so a drone that the map builder leaves in the cloud must stay in it here. Three questions (see AskMap); answers that do not come are asked for again after 3 s
void DepthEstimation::AskDrones() {
  int gen;
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (drones_said_ != 0 || !(drones_ask_ || gated_ask_ || tracked_ask_)) return;
    if (asked_drones_ > 0 && SteadyNs() - drones_asked_at_ < 3000000000) return;
    asked_drones_ = 3;
    drones_asked_at_ = SteadyNs();
    gen = ++drones_gen_;                                                        // (an answer to an earlier round, or of the map builder before, counts no longer)
  }
  using rcl_interfaces::msg::ParameterType;
  using Future = rclcpp::Client<rcl_interfaces::srv::GetParameters>::SharedFuture;
  const std::string who = map_builder_;
  // its swarm_frames without its own frame are the drones it cuts out, also when that is none (the two answers come in any order)
  const auto apply = [this, who] {
    if (!drones_ask_ || swarm_known_ != 1) return;
    std::vector<std::string> frames;
    std::string names;
    for (const std::string& f : swarm_said_)
      if (f != frame_id_ && f != builder_frame_ && !f.empty()) { frames.push_back(f); names += (names.empty() ? "'" : ", '") + f + "'"; }
    if (drones_applied_ && frames == drone_frames_) return;
    drone_frames_ = frames;
    drones_applied_ = true;
    if (names.empty())
      RCLCPP_INFO(get_logger(), "map_cloud: the map builder %s cuts no drone out of the cloud (its swarm_frames names none): this node takes none out either", who.c_str());
    else
      RCLCPP_INFO(get_logger(), "map_cloud: the map builder %s cuts out the drones %s (its swarm_frames): these are the other drones here as well", who.c_str(), names.c_str());
  };
  auto swarm = std::make_shared<rcl_interfaces::srv::GetParameters::Request>();
  swarm->names = {"swarm_frames"};
  ask_map_->async_send_request(swarm, [this, apply, gen, who](Future answer) {
    const auto& v = answer.get()->values;
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (gen != drones_gen_) return;
    if (--asked_drones_ == 0) drones_said_ = 1;
    if (v.size() == 1 && v[0].type == ParameterType::PARAMETER_STRING_ARRAY) {
      swarm_said_ = v[0].string_array_value;
      swarm_known_ = 1;
      apply();
    } else if (swarm_known_ == 0) {
      swarm_known_ = 2;
      if (drones_ask_)
        RCLCPP_WARN(get_logger(), "map_cloud: the map builder %s does not say which drones it cuts out of the cloud (it has no swarm_frames): NO drone is taken out by this node. Name "
                    "them in other_drones if they are to be", who.c_str());
    }
  });
  auto own = std::make_shared<rcl_interfaces::srv::GetParameters::Request>();
  own->names = {"agent_frame"};
  ask_map_->async_send_request(own, [this, apply, gen](Future answer) {
    const auto& v = answer.get()->values;
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (gen != drones_gen_) return;
    if (--asked_drones_ == 0) drones_said_ = 1;
    if (v.size() == 1 && v[0].type == ParameterType::PARAMETER_STRING) builder_frame_ = v[0].string_value;
    apply();
  });
  auto gated = std::make_shared<rcl_interfaces::srv::GetParameters::Request>();
  gated->names = {"gated_frames", "tracked_topic", "tracked_timeout_s"};
  ask_map_->async_send_request(gated, [this, who, gen](Future answer) {
    const auto& v = answer.get()->values;
    std::string topic, names;
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      if (gen != drones_gen_) return;
      if (--asked_drones_ == 0) drones_said_ = 1;
      if (v.size() != 3) return;                                               // a map builder without gated drones: every drone of its list is always cut out
      if (gated_ask_ && v[0].type == ParameterType::PARAMETER_STRING_ARRAY) {
        const std::vector<std::string>& frames = v[0].string_array_value;
        if (v[2].type == ParameterType::PARAMETER_DOUBLE && v[2].double_value > 0) tracked_timeout_ = v[2].double_value;
        tracked_.Set(frames, tracked_timeout_);
        for (const std::string& f : frames) names += (names.empty() ? "'" : ", '") + f + "'";
      }
      if (tracked_ask_ && v[1].type == ParameterType::PARAMETER_STRING) topic = v[1].string_value;
      if (!names.empty())
        RCLCPP_INFO(get_logger(), "map_cloud: the map builder %s cuts out %s only while relative localisation tracks them (its gated_frames%s%s%s): so does this node. A drone that is not "
                    "tracked stays in the cloud and stands in the map as an obstacle", who.c_str(), names.c_str(), topic.empty() ? "; NO tracked_topic: never" : ", announced on '",
                    topic.c_str(), topic.empty() ? "" : "'");
    }
    if (!topic.empty()) ListenTracked(topic);
  });
}

// The list of the drones that relative localisation tracks now (std_msgs/String, as the map builder reads it)
void DepthEstimation::ListenTracked(const std::string& topic) {
  std::lock_guard<std::mutex> lock(map_mutex_);
  if (sub_tracked_ && topic == sub_tracked_->get_topic_name()) return;
  rclcpp::SubscriptionOptions o;
  o.callback_group = listen_group_;
  sub_tracked_ = create_subscription<std_msgs::msg::String>(topic, rclcpp::QoS(10), [this](std_msgs::msg::String::ConstSharedPtr m) { tracked_.Heard(m->data, now().seconds()); }, o);
  tracked_topic_ = topic;
}

// Four times per second: does the map builder still send maps while clouds go out? The planner flies on with the last map, and no other program says so
void DepthEstimation::WatchMaps() {
  const int64_t t = SteadyNs(), cloud = cloud_at_;
  const auto seconds = [t](int64_t since) { return 1e-9 * static_cast<double>(t - since); };
  const double most = std::max(max_rate_ > 0 ? std::max(1.0, 3 / max_rate_) : 1.0, std::min(3.0, 3 * map_every_));   // (as Watch() for the clouds; longer for a map builder whose maps always come seldom)
  if (cloud == 0 || no_cloud_at_ == 0 || seconds(cloud) > most) no_cloud_at_ = t;              // (without clouds there are no maps, and Watch() says that)
  else if (seconds(looked_at_) < 1 && 1e-9 * static_cast<double>(cloud - cloud_seen_) > most) no_cloud_at_ = cloud;   // (a pause of the clouds has ended since the last look: their map comes later)
  cloud_seen_ = cloud;
  looked_at_ = t;
  const bool first = map_at_ == 0;                                                             // none has come yet
  const bool nobody = first && fleet_ && map_topic_.empty();                                   // no map builder is there, or it has ended before its first map
  const double without = seconds(nobody ? no_cloud_at_ : std::max(first ? found_at_ : map_at_, no_cloud_at_));
  if (nobody ? without > 10 : first ? sub_map_ && without > 5 : without > most) {
    const int kind = nobody ? 1 : first ? 2 : 3;
    char s[480];
    if (nobody)
      std::snprintf(s, sizeof s, "NO MAP BUILDER: clouds have been going out for %.0f s, and no program reads them and publishes maps. It does not run, it has ended, it reads another topic, or it still waits for this node's "
                    "answer about the cameras (then start it again). DO NOT TAKE OFF", without);
    else if (first)
      std::snprintf(s, sizeof s, "NO MAP yet from %s, which has been reading the clouds for %.0f s: it has no pose of '%s' and throws them away. DO NOT TAKE OFF: "
                    "look at the pose, else start the map builder again on the ground", map_builder_.c_str(), without, frame_id_.c_str());
    else
      std::snprintf(s, sizeof s, "NO MAP for %.1f s from %s although the clouds go out: it has ended, it hangs, or it has no pose of '%s' and throws them away. THE PLANNER FLIES ON WITH THE LAST MAP: "
                    "hold or land. Never start the map builder again in flight", without, map_builder_.c_str(), frame_id_.c_str());
    if (kind != no_map_kind_ || seconds(maps_said_at_) > (nobody ? 60 : without < 20 ? 1.9 : 30)) {   // (seldom after a while: this node often runs on after a landing)
      if (nobody) RCLCPP_WARN(get_logger(), "%s (README \"Before you fly\")", s);              // (on the bench this can be on purpose)
      else RCLCPP_ERROR(get_logger(), "%s (README \"Before you fly\")", s);
      maps_said_at_ = t;
      no_map_kind_ = kind;
    }
    if (no_map_since_ == 0) no_map_since_ = first ? t : map_at_;
    no_map_ = s;
  } else if (no_map_since_ != 0 && map_at_ > no_map_since_) {
    RCLCPP_WARN(get_logger(), "MAPS AGAIN on %s after %.1f s without one", map_topic_.c_str(), 1e-9 * static_cast<double>(map_at_ - no_map_since_));
    no_map_since_ = maps_said_at_ = 0;
    no_map_kind_ = 0;
    no_map_.clear();
  }
}

void DepthEstimation::Report() {
  Stat s;
  {
    std::lock_guard<std::mutex> lock(stat_mutex_);
    s = stat_;
    stat_ = Stat();
  }
  if (s.sets_in == 0) return;                                                  // (Watch() has said it)
  if (!slow_reason_.empty())
    RCLCPP_WARN_THROTTLE(get_logger(), Steady(), 60000, "Network f8 runs because %s cannot: %s", name_.c_str(), slow_reason_.c_str());
  if (map_cloud_) {                                                            // the cloud for a map of voxels: how many clouds had their pose
    const uint64_t sorted = map_sorted_.exchange(0), unsorted = map_unsorted_.exchange(0), places = map_places_.exchange(0), in_zone = map_in_zone_.exchange(0), single = map_single_.exchange(0);
    const uint64_t carried = map_carried_.exchange(0), untracked = map_untracked_.exchange(0), left_out = map_left_out_.exchange(0);
    if (left_out > 0 && 20 * left_out >= sorted + unsorted + left_out)
      RCLCPP_WARN_THROTTLE(get_logger(), Steady(), 30000, "map_cloud: %lu of the last %lu clouds were LEFT OUT, because the pose of '%s' for their stamp had not come %.0f ms after they were "
                           "finished and its newest pose was more than %.0f ms older. Do the poses on /tf come late or in bursts?", static_cast<unsigned long>(left_out),
                           static_cast<unsigned long>(sorted + unsorted + left_out), frame_id_.c_str(),
                           wait_for_pose_ ? std::max(map_wait_ms_, 1e-6 * static_cast<double>(PoseWait::kLongest)) : map_wait_ms_, 1e-6 * kCarry);
    std::string frame;
    { std::lock_guard<std::mutex> lock(map_mutex_); frame = map_frame_; }
    if (unsorted > 0 && 10 * unsorted >= sorted + unsorted)
      RCLCPP_WARN_THROTTLE(get_logger(), Steady(), 30000,
                           "map_cloud: NO POSE of '%s' in '%s' on /tf for %lu of the last %lu clouds (within %.0f ms of their end). Their points that only end rays are thinned in cells of the drone's "
                           "own frame, and a map with small voxels MARKS SOME OF THEM AS OBSTACLES; other drones are not taken out here. Is the drone's pose sent, with this frame as its parent "
                           "(map_frame)? (docs/map_cloud.md)", frame_id_.c_str(), frame.c_str(), static_cast<unsigned long>(unsorted), static_cast<unsigned long>(sorted + unsorted), map_wait_ms_);
    if (verbose_ && sorted)
      RCLCPP_INFO(get_logger(), "map_cloud: %lu of %lu clouds sorted into the map's voxels (%lu of them with a pose that was carried on; %lu more left out for want of a pose; %.0f single points "
                  "a cloud); other drones taken out: %.1f a cloud, %.0f readings in their zones a cloud; drones left in because they are not tracked: %.1f a cloud",
                  static_cast<unsigned long>(sorted), static_cast<unsigned long>(sorted + unsorted), static_cast<unsigned long>(carried), static_cast<unsigned long>(left_out),
                  static_cast<double>(single) / sorted, static_cast<double>(places) / sorted, static_cast<double>(in_zone) / sorted, static_cast<double>(untracked) / sorted);
  }
  if (!verbose_ || s.sets_out == 0) return;
  const double n = static_cast<double>(s.sets_out);
  const std::string left = s.left_out ? ", " + std::to_string(s.left_out) + (f10_ ? " left out (max_rate, or no time for them)" : " left out by max_rate") : "";
  RCLCPP_INFO(get_logger(),
              "%.1f Hz out (%.1f Hz in, %lu dropped, %lu bad%s); per set: decode%s %.1f ms after the 4th image, GPU %.1f ms, cloud + publish %.1f ms; "
              "from the arrival of the 4th image to the published cloud %.0f ms (max %.0f); from the image stamp %.0f ms (max %.0f); %.0f points%s",
              n / 5.0, s.sets_in / 5.0, static_cast<unsigned long>(s.dropped), static_cast<unsigned long>(s.bad), left.c_str(), gpu_pre_ ? "" : " + pieces",
              s.prep_ms / n, s.gpu_ms / n,
              s.post_ms / n, s.internal_ms / n, s.internal_max_ms, s.latency_ms / n, s.latency_max_ms, s.points / n, wait_for_pose_ ? "; with the waiting for the pose" : "");
}

void DepthEstimation::Lost(const std::string& why) {
  std::lock_guard<std::mutex> lock(stat_mutex_);
  lost_why_ = why;
  lost_at_ = SteadyNs();
}

// Nobody behind this node notices by himself that the clouds stay away: the map just gets old. So the log (and with it /rosout) says it after one second
// without a cloud, repeats it every two seconds, and names what stands in the way.
void DepthEstimation::Watch() {
  const int64_t t = SteadyNs(), last = cloud_at_;
  const auto old = [t](int64_t at, double s) { return at == 0 || static_cast<double>(t - at) > s * 1e9; };
  const auto seconds = [t](int64_t since) {
    char s[24];
    std::snprintf(s, sizeof s, "%.1f s", static_cast<double>(t - since) * 1e-9);
    return std::string(s);
  };
  if (last != 0 && !old(last, max_rate_ > 0 ? std::max(1.0, 3 / max_rate_) : 1.0)) {
    if (silent_since_ != 0) RCLCPP_WARN(get_logger(), "CLOUDS AGAIN after %.1f s without one", static_cast<double>(last - silent_since_) * 1e-9);
    silent_since_ = 0;
    return;
  }
  if (last == 0 && !old(start_at_, 5.0)) return;                               // the cameras may start after this node
  std::string why, none;
  int without = 0;
  for (int k = 0; k < 4; ++k)
    if (old(image_at_[k], 0.5)) none += (without++ ? ", cam" : "cam") + std::to_string(k) + " (" + topics_[k] + ")";
  const int64_t gpu = gpu_since_, send = send_since_;
  if (without == 4) {
    why = "no images from any camera: does the driver run, are the topic names right (" + topics_[0] + ", ...)?";
  } else if (without > 0) {
    why = "no images from " + none + ", the other cameras deliver";
  } else if (old(set_at_, 0.5)) {
    why = std::string("all cameras deliver, but no four images belong together: ") +
          (approx_sync_ ? "their stamps are farther apart than sync_slop_seconds" : "their stamps are not identical (sync_policy approx allows sync_slop_seconds between them)");
  } else if (gpu != 0 && old(gpu, 0.5)) {
    why = "the GPU has been working on one image set for " + seconds(gpu) + ". If this does not end, restart the node";
  } else if (send != 0 && old(send, 0.5)) {
    why = "a cloud has been waiting to be sent for " + seconds(send) + ": does a reader of the topic hang?";
  } else {
    if (!old(sets_since_, 1.0)) return;                                        // the image sets have only just begun to come (again): the first cloud is on its way (it needs 50 ms)
    std::lock_guard<std::mutex> lock(stat_mutex_);
    why = old(lost_at_, 2.0) ? "image sets come in, but none gets through: too little processor or GPU time?" : lost_why_;
  }
  if (last == 0) {
    RCLCPP_WARN_THROTTLE(get_logger(), Steady(), 10000, "NO CLOUD yet: %s", why.c_str());
  } else {
    silent_since_ = last;
    RCLCPP_ERROR_THROTTLE(get_logger(), Steady(), 2000, "NO CLOUD for %s: %s", seconds(last).c_str(), why.c_str());
  }
}

}  // namespace depth_estimation
