// ROS 2 node around the F7 pipeline: four synchronised fisheye images in, point clouds in the body frame out.
#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/typesupport_helpers.hpp>
#include <rcl_interfaces/srv/get_parameters.hpp>
#include <rcl_interfaces/srv/list_parameters.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include "depth_estimation_ros2/view_cones.hpp"
#include "depth_estimation_ros2/calibration_watch.hpp"
#include "depth_estimation_ros2/covered_camera.hpp"
#include "depth_estimation_ros2/f7_pipeline.hpp"
#include "depth_estimation_ros2/map_pace.hpp"
#include "depth_estimation_ros2/msg/camera_info.hpp"
#include "depth_estimation_ros2/pose_store.hpp"
#include "depth_estimation_ros2/tracked_drones.hpp"
#include "depth_estimation_ros2/pose_wait.hpp"
#include "depth_estimation_ros2/rate_limit.hpp"
#include "depth_estimation_ros2/srv/get_camera_info.hpp"
#include "depth_estimation_ros2/workers.hpp"

namespace depth_estimation {

class DepthEstimation : public rclcpp::Node {
 public:
  explicit DepthEstimation(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
  ~DepthEstimation() override;

 private:
  // The compressed images of one stamp whose decoding began when they arrived, before their set is complete. It owns the image buffer until the set
  // goes on to the GPU; a set that never gets complete gives it back when the last of its images is decoded.
  struct Early {
    Early(DepthEstimation* n, int64_t s, uint8_t* b) : node(n), stamp(s), buf(b) {}
    ~Early() { if (buf) node->GiveBack(buf); }      // never destroy one while mutex_ is held
    Early(const Early&) = delete;
    Early& operator=(const Early&) = delete;
    DepthEstimation* const node;
    const int64_t stamp;
    uint8_t* buf;
    std::array<sensor_msgs::msg::CompressedImage::ConstSharedPtr, 4> msg;
    std::array<std::future<std::string>, 4> job;    // what Decode() says about them
  };
  // One four-camera set as it arrives: either compressed or raw messages, all with the same stamp.
  struct ImageSet {
    std::shared_ptr<Early> early;                   // may be missing: then its images are decoded when it is complete
    builtin_interfaces::msg::Time stamp;
    std::array<sensor_msgs::msg::CompressedImage::ConstSharedPtr, 4> compressed;
    std::array<sensor_msgs::msg::Image::ConstSharedPtr, 4> raw;
    rclcpp::Time received;
  };
  struct Prepared {
    builtin_interfaces::msg::Time stamp;
    rclcpp::Time received;
    uint8_t* pieces = nullptr;  // images (GPU preprocessing) or pieces
    double prep_ms = 0;
    unsigned black = 0;         // bit k: the picture of camera k shows nothing (covered_camera.hpp)
    bool look = false;          // the calibration alarm looks at this set when its cloud is out, and gives the images back
  };

  void DeclareParameters();
  void Load();
  void BuildPipeline(const F7Pipeline::Options& standard, const std::string& models, bool own_engine, const std::array<cv::Mat, 4>& keep);
  void Subscribe();
  void End();                                               // of the threads: destructor, or a start that fails
  void OnCompressed(int cam, const sensor_msgs::msg::CompressedImage::ConstSharedPtr& msg);
  void OnRaw(int cam, const sensor_msgs::msg::Image::ConstSharedPtr& msg);
  void Offer(std::shared_ptr<ImageSet> set);
  void SayRate();
  bool Wants(int64_t stamp) const;
  void Listen();
  void WatchMaps();
  void PrepLoop();
  void GpuLoop();
  void PublishLoop();
  void PoseLoop();
  void SendHeld();
  void TellPoses(int64_t stamp, double waited_ms, bool in_vain);
  void BeginEarly(int cam, const sensor_msgs::msg::CompressedImage::ConstSharedPtr& msg);
  void GiveBack(uint8_t* buf);
  std::string Decode(int cam, const sensor_msgs::msg::CompressedImage* compressed, const sensor_msgs::msg::Image* raw, uint8_t* dst);
  bool Prepare(ImageSet& set, uint8_t* buf);
  void Publish(const Prepared& in, const F7Pipeline::Output& out, const F7Timing& tm);
  void Count(const Prepared& in, const F7Timing& tm, size_t points, double post_ms);
  void PublishDebug(const builtin_interfaces::msg::Time& stamp, const F7Pipeline::Output& out);
  void SetView(const std::array<cv::Mat, 4>& keep);
  void SetUpAlarm(const std::array<cv::Mat, 4>& keep);
  void EndLook(const Prepared& in);
  void AlarmLoop();
  void WriteRowMap(const CalibrationWatch::Verdict& v);
  void Tell(const CalibrationWatch::Verdict& v, double time);
  void OnCameraInfo(const std::shared_ptr<depth_estimation_ros2::srv::GetCameraInfo::Request> req,
                    std::shared_ptr<depth_estimation_ros2::srv::GetCameraInfo::Response> res);
  void Report();
  void Watch();
  void Lost(const std::string& why);

  // parameters
  std::vector<std::string> topics_;
  bool use_compressed_ = true;
  bool approx_sync_ = false;
  double sync_slop_ = 0.005;
  std::string calibration_file_, lens_terms_file_, body_mask_dir_, engine_path_, frame_id_, combined_topic_, camera_topic_prefix_;
  std::string refine_model2_;  // R28 cascade: optional second stage weights ("" = off)
  std::string protect_model_;  // R30: optional learned protection mask of the stage's rule ("" = off)
  double protect_threshold_ = 0.0;  // its probability threshold (<= 0: the file's default)
  std::string refine_model_;  // weights of the fine refinement stage of mode refine ("" or "auto" = its default file; without the stage: depth_mode f7)
  std::string depth_mode_;    // round 34: f7 | refine | refine4 (F7Pipeline::ApplyMode)
  std::string network_;       // f7 | f8 | f9 | f10: which version of the network (F7Pipeline::EngineFileForMode, FastEngineFile)
  bool f9_ = false;           // f9 or f10 was asked for, or an engine of theirs was given as engine_path: the defaults that belong to them (DeclareParameters())
  bool f10_ = false;          // ... and it is f10
  std::string name_ = "f9";   // the name of the one that was asked for, for the log
  std::string fast_engine_;   // round 37: auto | true | false: the engine of f9, with the network's own kernels + the direct stages (docs/engines.md)
  std::string slow_reason_;   // ... why f8 runs although f9 was asked for ("" = as asked)
  bool second_look_ = false;     // the fast engine for five pairs per run (docs/how_it_works.md)
  bool fast_ = false;            // the fast engine is running
  std::string models_dir_;    // round 34: folder of the model files and engines ("" = <share>/models; the launch files pass <root>/models)
  double disp_offset_ = 0.0;  // engine disparity offset correction (grid px; 0 = off)
  std::vector<double> theta_max_, body_from_calib_;
  double fov_limit_deg_ = 103.0;
  double camera_distance_ = 0;                              // between neighbouring cameras on the drone [m]; 0 = not known
  bool publish_combined_ = true, publish_cameras_ = false, debug_grid_ = false, verbose_ = false, gpu_pre_ = true;
  int debug_every_ = 3;
  double info_hfov_deg_ = 0, info_vfov_deg_ = 0, info_tilt_deg_ = 0;
  int info_cones_ = 4;
  bool alarm_ = true, alarm_write_map_ = false;   // the calibration alarm (docs/calibration_and_masks.md); it only warns
  double alarm_limit_ = 0, alarm_period_ = 1.0;
  std::string alarm_map_;
  CloudOptions cloud_opt_;
  double safe_share_ = 0.1;   // f10: the probability that something stands in front of a stop (sure_or_safe.hpp)
  double covered_voxel_ = 0;           // voxel size [m] of the map builder; 0: pictures that show nothing are not looked for
  CoveredCamera covered_;
  CoveredCamera covered_unsorted_;     // with map_cloud: the keep points at covered_camera_voxel itself, for a cloud that goes out unsorted
  bool covered_far_ = false;           // ... and they are in use (the map's voxels are smaller)

  // pipeline
  RigCalib rig_;
  std::unique_ptr<PiecePreprocessor> pre_;
  std::unique_ptr<F7Pipeline> pipe_;
  std::unique_ptr<CloudBuilder> cloud_;
  double columns_ = 0.0;      // the network's column rate: 1 | 1.5 | 2 (F7Pipeline::Options::hx); 0 = the default of the network and mode (Load())
  int columns_grid_w_ = 0;    // ... on pair windows of this many grid columns (0: 384 at 1.5, 512 at 2 = 116 deg)
  std::vector<ViewCone> view_;   // what ~/get_camera_info reports (SetView())
  bool view_auto_ = false;       // ... worked out from the calibration and the body masks

  // synchronisation of the four topics (messages waiting for their partners, by stamp)
  std::mutex sync_mutex_;
  std::array<std::deque<sensor_msgs::msg::CompressedImage::ConstSharedPtr>, 4> wait_compressed_;
  std::array<std::deque<sensor_msgs::msg::Image::ConstSharedPtr>, 4> wait_raw_;

  // hand-over: newest complete set -> preparation thread -> GPU thread (older work is dropped, never queued)
  std::mutex mutex_;
  std::condition_variable cv_set_, cv_ready_;
  std::shared_ptr<ImageSet> newest_;
  double max_rate_ = 0;              // clouds per second at most (0: one per set) ...
  RateLimit limit_;                  // ... and which sets are worked on for it
  double could_ = 0;                 // image sets per second that the network can do here (timed at the start, when there is a limit)
  bool listen_ = false;              // max_rate_auto: every image set as long as the map builder keeps up with that ...
  MapPace pace_;                     // ... which the times of its maps tell
  rclcpp::CallbackGroup::SharedPtr listen_group_;      // for all below, one at a time: the images do not wait for them
  rclcpp::TimerBase::SharedPtr listen_timer_, maps_timer_;
  rclcpp::GenericSubscription::SharedPtr sub_map_;     // the maps, as bytes that nobody looks into: this package does not know their type
  std::string map_topic_, map_builder_;
  std::array<uint8_t, RMW_GID_STORAGE_SIZE> map_gid_{};       // ... and the program itself: one that was started again under the same name is another one
  rclcpp::Client<rcl_interfaces::srv::ListParameters>::SharedPtr ask_;   // is its fault cured? ...
  int cured_ = -1;                                     // ... it says: 1 yes, 0 no, -1 no answer yet
  int64_t asked_at_ = 0;
  bool fleet_ = false;                                 // the type of the maps is known here, so the map builder of the fleet belongs to it
  int64_t cloud_seen_ = 0, looked_at_ = 0;             // the last cloud at the last look, and when that was
  int no_map_kind_ = 0;                                // the log has said: 0 nothing, 1 NO MAP BUILDER, 2 NO MAP yet, 3 NO MAP for
  int64_t map_at_ = 0, found_at_ = 0, no_cloud_at_ = 0, no_map_since_ = 0, maps_said_at_ = 0;   // the last map (0: none yet); since when the map builder is known; when no clouds went out last; the last map before a pause that has been reported; when the log has said so last
  double map_every_ = 0;                               // from one map to the next [s], averaged
  std::string no_map_;                                 // what the log says about this pause
  int listen_said_ = 0;                                // what the log has said last ...
  std::chrono::steady_clock::time_point listen_said_at_{};   // ... and when
  bool have_ready_ = false;
  Prepared ready_;
  static constexpr int kBuffers = 3;           // input buffers: one that is filled, one that waits, one on the GPU (and one more for the calibration alarm)
  std::vector<uint8_t*> free_pieces_;
  std::shared_ptr<Early> early_;     // the newest set whose images are arriving (subscription callbacks only)
  int older_ = 0;                    // ... images with an older stamp than that one, since it began
  std::array<std::mutex, 4> decode_mutex_;   // per camera: one image at a time, for the two below
  std::array<cv::Mat, 4> decoded_;   // fast engine: the decoded BGR images before the alpha channel is added
  std::array<FastJpeg, 4> jpeg_;
  bool fast_decode_ = false;         // decode the images as they arrive, and JPEG images with the package's own decoder ...
  bool fast_jpeg_ = false;           // ... which gives OpenCV's pixels here (checked at the start)
  std::unique_ptr<Workers> decoders_, builders_;   // threads for the images (two per camera) and for the four windows of the cloud (with the calling one)
  std::atomic<bool> stop_{false};
  std::thread prep_thread_, gpu_thread_, pub_thread_;
  // GPU thread -> publishing thread (newest result only)
  struct Result {
    Prepared in;
    F7Timing tm;
    std::vector<float> q, trust;
    std::vector<uint8_t> state;
  };
  std::mutex pub_mutex_;
  std::condition_variable cv_pub_;
  Result pub_next_;
  bool pub_has_next_ = false;
  // wait_for_pose: finished clouds that are held until the pose for their stamp has arrived (pose_wait.hpp). The publishing thread holds them, and builds the next ones meanwhile
  struct Held {
    sensor_msgs::msg::PointCloud2 cloud;
    Prepared in;
    F7Timing tm;
    size_t points;
    double post_ms;
    std::chrono::steady_clock::time_point since;
  };
  bool wait_for_pose_ = false;
  PoseWait poses_;
  std::deque<Held> held_;                      // (publishing thread only) the oldest first
  std::vector<sensor_msgs::msg::PointCloud2> spare_;   // ... messages that are out: their memory is used again
  std::atomic<bool> holds_{false};             // somebody has to be told when a pose arrives
  rclcpp::CallbackGroup::SharedPtr pose_group_;        // of no executor: PoseLoop() takes the transforms itself
  rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr sub_poses_;
  std::thread pose_thread_;
  PoseWait::Poses poses_said_ = PoseWait::Poses::kUnknown;                     // what the log has said last ...
  std::chrono::steady_clock::time_point poses_said_at_{}, poses_told_at_{};    // ... and when; the last time on /diagnostics
  // map_cloud: the cloud for a map of voxels (map_cloud.hpp), with the poses heard on /tf (pose_store.hpp)
  bool map_cloud_ = false;
  std::string map_frame_;                      // the map's frame: the parent of the poses on /tf
  std::vector<std::string> drone_frames_;      // the other drones' frames ... (with drones_auto_, gated_*_ and tracked_*_ under map_mutex_ once the threads run: the map builder's answers change them)
  bool drones_auto_ = false;                   // ... or (other_drones "names") every frame that is named like the cloud's own with another number
  bool drones_ask_ = false;                    // other_drones "auto": the map builder's swarm_frames, and none until it has said them
  bool drones_applied_ = false;                // ... it has, and drone_frames_ are those
  int swarm_known_ = 0;                        // 1: the map builder has said its swarm_frames (swarm_said_); 2: it has no such list
  int drones_gen_ = 0;                         // the round of questions about the drones that counts
  int64_t drones_asked_at_ = 0;
  int range_said_ = 0;                         // 1: the map builder has said the size of its map; 2: it has no such size
  int64_t range_asked_at_ = 0;
  bool gated_ask_ = false, tracked_ask_ = false;   // gated_drones / tracked_topic "auto": the map builder's gated_frames and tracked_topic
  double tracked_timeout_ = 0.5;
  std::string tracked_topic_;                  // the topic listened to ("" = none)
  TrackedDrones tracked_;                      // the drones that are cut out only while relative localisation tracks them (tracked_drones.hpp)
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sub_tracked_;
  int drones_said_ = 0;                        // 1: the map builder has said its drones' frames; 2: it has no such parameters
  void ListenTracked(const std::string& topic);
  std::string drone_stem_;                     // the cloud's frame without its number ("nxt")
  double map_wait_ms_ = 15.0;                  // so long a finished set waits for the pose of its stamp
  PoseStore store_;
  mutable std::mutex map_mutex_;               // map_opt_, map_frame_ and the drones' frames: the map builder's answers come in another thread
  MapCloudOptions map_opt_;
  int map_said_ = 0;                           // 1: the map builder has said its voxels; 2: it has other names for them
  int64_t map_asked_at_ = 0;
  rclcpp::Client<rcl_interfaces::srv::GetParameters>::SharedPtr ask_map_;
  int asked_drones_ = 0;                       // how many of the three questions about the drones are out
  std::vector<std::string> swarm_said_;        // the map builder's swarm_frames ...
  std::string builder_frame_;                  // ... and its own agent_frame (which is no other drone)
  MapCloud map_stage_;                         // (publishing thread only, as the next two lines)
  std::vector<float> stops_xyz_, map_xyz_;
  std::vector<std::string> drones_now_;
  std::atomic<uint64_t> map_sorted_{0}, map_unsorted_{0}, map_places_{0}, map_in_zone_{0}, map_single_{0};   // since the last report: clouds with and without a pose, drones' places used, readings in zones, single points
  std::atomic<uint64_t> map_carried_{0};       // ... and clouds sorted with a pose that was carried on
  std::atomic<uint64_t> map_untracked_{0};     // ... and drones' places left unused, because the drone is not tracked
  std::atomic<uint64_t> map_left_out_{0};      // ... and clouds left out, because their pose was late by more than kCarry
  static constexpr int64_t kCarry = 30000000;  // so far beyond its newest pose the drone's own pose is carried on [ns]
  static constexpr int64_t kFlowing = 300000000;   // poses come: the newest one is nearer to the cloud's stamp than this [ns]
  std::mutex pose_mutex_;
  std::condition_variable cv_pose_;            // a pose of the cloud's frame has come
  // The other drones' frames among the frames heard (PoseLoop)
  bool IsOtherDrone(const std::string& frame) const;
  void AskMap();
  void AskDrones();
  // Publishing thread -> calibration alarm, about once per second: the result whose cloud is out, with its images. Nobody waits for the alarm's thread, and
  // it has an image buffer of its own, so the clouds and their times are the same with and without it
  std::unique_ptr<CalibrationWatch> calib_watch_;
  std::thread alarm_thread_;
  std::mutex alarm_mutex_;
  std::condition_variable cv_alarm_;
  Result alarm_next_;
  bool alarm_has_next_ = false;
  std::atomic<bool> alarm_busy_{false};        // a set is on its way to the alarm or being looked at
  std::chrono::steady_clock::time_point next_look_{};   // (GPU thread only)
  // ... the rest in the alarm's thread only
  int verdicts_ = 0, alarms_ = 0;              // since the start
  int alarm_said_ = 0;                         // "the file fits": 1 = said for the rows, 2 = for the distances as well
  bool alarm_rang_ = false;                    // "the file does not fit" was said since the start
  double alarm_start_ = -1;                    // [s] first look
  double alarm_whole_since_ = -1;              // [s] since then every look has compared all four pairs, without an alarm
  std::vector<CalibrationWatch::Match> map_matches_;    // for the row map that is to be written
  int map_looks_ = 0;

  // ROS interfaces
  std::array<rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr, 4> sub_compressed_;
  std::array<rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr, 4> sub_raw_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_combined_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_safe_;   // safe cloud: only the points it added (for a look; built when subscribed)
  std::array<rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr, 4> pub_camera_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr pub_debug_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr pub_diagnostics_;
  rclcpp::Service<depth_estimation_ros2::srv::GetCameraInfo>::SharedPtr srv_info_;
  rclcpp::TimerBase::SharedPtr report_timer_, watch_timer_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr on_set_;   // refuses changes while the node runs

  // statistics (since the last report)
  std::mutex stat_mutex_;
  struct Stat {
    uint64_t sets_in = 0, sets_out = 0, dropped = 0, points = 0, bad = 0, left_out = 0;
    double prep_ms = 0, gpu_ms = 0, post_ms = 0, latency_ms = 0, latency_max_ms = 0, internal_ms = 0, internal_max_ms = 0;
  } stat_;
  uint64_t frame_count_ = 0;

  // Watch(): is there a new cloud, and if not, what stands in its way. Times of a clock that nobody sets [ns], 0 = never
  std::array<std::atomic<int64_t>, 4> image_at_{};     // the last image of each camera
  std::atomic<int64_t> set_at_{0}, cloud_at_{0};       // the last complete set, the last cloud
  std::atomic<int64_t> sets_since_{0};                 // since when complete sets come in without a break of half a second
  std::atomic<int64_t> gpu_since_{0}, send_since_{0};  // since when the GPU / the building and sending of the cloud works on one set; 0 = it does not
  int64_t start_at_ = 0, silent_since_ = 0;            // start of the node; the last cloud before a pause that has been reported
  std::string lost_why_;                               // why the last lost set gave no cloud (stat_mutex_) ...
  int64_t lost_at_ = 0;                                // ... and when that was
  std::array<std::vector<float>, 4> xyz_, safe_xyz_;   // per window: the points of the cloud, and the ones among them that the safe cloud added
  sensor_msgs::msg::PointCloud2 cloud_msg_;            // kept from set to set: its 3 MB are not allocated and cleared every time
};

}  // namespace depth_estimation
