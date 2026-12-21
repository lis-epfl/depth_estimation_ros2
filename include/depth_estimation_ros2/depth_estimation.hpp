// ROS 2 node around the F7 pipeline: four synchronised fisheye images in, point clouds in the body frame out.
#pragma once
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include "depth_estimation_ros2/f7_pipeline.hpp"
#include "depth_estimation_ros2/msg/camera_info.hpp"
#include "depth_estimation_ros2/srv/get_camera_info.hpp"

namespace depth_estimation {

class DepthEstimation : public rclcpp::Node {
 public:
  explicit DepthEstimation(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
  ~DepthEstimation() override;

 private:
  // One four-camera set as it arrives: either compressed or raw messages, all with the same stamp.
  struct ImageSet {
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
  };

  void DeclareParameters();
  void Load();
  void Subscribe();
  void OnCompressed(int cam, const sensor_msgs::msg::CompressedImage::ConstSharedPtr& msg);
  void OnRaw(int cam, const sensor_msgs::msg::Image::ConstSharedPtr& msg);
  void Offer(std::shared_ptr<ImageSet> set);
  void PrepLoop();
  void GpuLoop();
  void PublishLoop();
  bool Prepare(const ImageSet& set, uint8_t* buf);
  void Publish(const Prepared& in, const F7Pipeline::Output& out, const F7Timing& tm);
  void PublishDebug(const builtin_interfaces::msg::Time& stamp, const F7Pipeline::Output& out);
  void OnCameraInfo(const std::shared_ptr<depth_estimation_ros2::srv::GetCameraInfo::Request> req,
                    std::shared_ptr<depth_estimation_ros2::srv::GetCameraInfo::Response> res);
  void Report();

  // parameters
  std::vector<std::string> topics_;
  bool use_compressed_ = true;
  bool approx_sync_ = false;
  double sync_slop_ = 0.005;
  std::string calibration_file_, lens_terms_file_, body_mask_dir_, engine_path_, frame_id_, combined_topic_, camera_topic_prefix_;
  std::string refine_model2_;  // R28 cascade: optional second stage weights ("" = off)
  std::string protect_model_;  // R30: optional learned protection mask of the stage's rule ("" = off)
  double protect_threshold_ = 0.0;  // its probability threshold (<= 0: the file's default)
  std::string refine_model_;  // optional fine refinement stage weights ("" = off)
  std::string depth_mode_;    // round 34: f7 | refine | refine4 (F7Pipeline::ApplyMode)
  std::string network_;       // round 35: f7 | f8 = which weights (F7Pipeline::EngineFileForMode)
  std::string models_dir_;    // round 34: folder of the model files and engines ("" = <share>/models; the launch files pass <root>/models)
  double disp_offset_ = 0.0;  // engine disparity offset correction (grid px; 0 = off)
  std::vector<double> theta_max_, body_from_calib_;
  double fov_limit_deg_ = 103.0;
  bool publish_combined_ = true, publish_cameras_ = false, debug_grid_ = false, verbose_ = false, gpu_pre_ = true;
  int debug_every_ = 3;
  double info_hfov_deg_ = 0, info_vfov_deg_ = 0, info_tilt_deg_ = 0;
  CloudOptions cloud_opt_;

  // pipeline
  RigCalib rig_;
  std::unique_ptr<PiecePreprocessor> pre_;
  std::unique_ptr<F7Pipeline> pipe_;
  std::unique_ptr<CloudBuilder> cloud_;
  double columns_ = 0.0;      // the network's column rate: 1 | 1.5 | 2 (F7Pipeline::Options::hx); 0 = the default of the network and mode (Load())
  int columns_grid_w_ = 0;    // ... on pair windows of this many grid columns (0: 384 at 1.5, 512 at 2 = 116 deg)

  // synchronisation of the four topics (messages waiting for their partners, by stamp)
  std::mutex sync_mutex_;
  std::array<std::deque<sensor_msgs::msg::CompressedImage::ConstSharedPtr>, 4> wait_compressed_;
  std::array<std::deque<sensor_msgs::msg::Image::ConstSharedPtr>, 4> wait_raw_;

  // hand-over: newest complete set -> preparation thread -> GPU thread (older work is dropped, never queued)
  std::mutex mutex_;
  std::condition_variable cv_set_, cv_ready_;
  std::shared_ptr<ImageSet> newest_;
  bool have_ready_ = false;
  Prepared ready_;
  std::vector<uint8_t*> free_pieces_;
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

  // ROS interfaces
  std::array<rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr, 4> sub_compressed_;
  std::array<rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr, 4> sub_raw_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_combined_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_safe_;   // safe cloud: only the points it added (for a look; built when subscribed)
  std::array<rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr, 4> pub_camera_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr pub_debug_;
  rclcpp::Service<depth_estimation_ros2::srv::GetCameraInfo>::SharedPtr srv_info_;
  rclcpp::TimerBase::SharedPtr report_timer_;

  // statistics (since the last report)
  std::mutex stat_mutex_;
  struct Stat {
    uint64_t sets_in = 0, sets_out = 0, dropped = 0, points = 0, bad = 0;
    double prep_ms = 0, gpu_ms = 0, post_ms = 0, latency_ms = 0, latency_max_ms = 0, internal_ms = 0, internal_max_ms = 0;
  } stat_;
  uint64_t frame_count_ = 0;
  std::array<std::vector<float>, 4> xyz_;
  std::vector<float> safe_xyz_;
};

}  // namespace depth_estimation
