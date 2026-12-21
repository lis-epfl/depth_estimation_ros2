#include "depth_estimation_ros2/depth_estimation.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/point_field.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>

namespace depth_estimation {
namespace {

using Clock = std::chrono::steady_clock;
double MsSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

int64_t Ns(const builtin_interfaces::msg::Time& t) { return static_cast<int64_t>(t.sec) * 1000000000LL + t.nanosec; }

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
  Load();
  if (publish_combined_) pub_combined_ = create_publisher<sensor_msgs::msg::PointCloud2>(combined_topic_, rclcpp::QoS(2));
  if (publish_cameras_) {
    for (int k = 0; k < 4; ++k)
      pub_camera_[k] = create_publisher<sensor_msgs::msg::PointCloud2>(camera_topic_prefix_ + std::to_string(k), rclcpp::QoS(2));
  }
  if (debug_grid_) pub_debug_ = create_publisher<sensor_msgs::msg::CompressedImage>("/depth/debug_grid/compressed", rclcpp::QoS(2));
  if (cloud_opt_.safe_fill_radius > 0) pub_safe_ = create_publisher<sensor_msgs::msg::PointCloud2>("/depth/pointcloud/safe_points", rclcpp::QoS(2));
  srv_info_ = create_service<depth_estimation_ros2::srv::GetCameraInfo>(
      "~/get_camera_info", std::bind(&DepthEstimation::OnCameraInfo, this, std::placeholders::_1, std::placeholders::_2));
  prep_thread_ = std::thread(&DepthEstimation::PrepLoop, this);
  gpu_thread_ = std::thread(&DepthEstimation::GpuLoop, this);
  pub_thread_ = std::thread(&DepthEstimation::PublishLoop, this);
  Subscribe();
  report_timer_ = create_wall_timer(std::chrono::seconds(5), std::bind(&DepthEstimation::Report, this));
  RCLCPP_INFO(get_logger(), "Ready: points in frame '%s' on %s (trust >= %.2f, range %.2f-%.1f m, every %d. pixel)", frame_id_.c_str(),
              combined_topic_.c_str(), cloud_opt_.trust_min, cloud_opt_.range_min, cloud_opt_.range_max, cloud_opt_.stride);
  if (cloud_opt_.safe_fill_radius > 0)
    RCLCPP_INFO(get_logger(), "Safe cloud: pixels below that trust give a point at the nearest continuation of the trusted surfaces within %d window pixels (%.1f deg)",
                cloud_opt_.safe_fill_radius, cloud_opt_.safe_fill_radius / 2.2);
}

DepthEstimation::~DepthEstimation() {
  stop_ = true;
  cv_set_.notify_all();
  cv_ready_.notify_all();
  cv_pub_.notify_all();
  if (prep_thread_.joinable()) prep_thread_.join();
  if (gpu_thread_.joinable()) gpu_thread_.join();
  if (pub_thread_.joinable()) pub_thread_.join();
}

void DepthEstimation::DeclareParameters() {
  topics_ = declare_parameter<std::vector<std::string>>(
      "input_image_topics", {"/oak_ffc_4p_driver_node/CAM_A/compressed", "/oak_ffc_4p_driver_node/CAM_B/compressed",
                             "/oak_ffc_4p_driver_node/CAM_C/compressed", "/oak_ffc_4p_driver_node/CAM_D/compressed"});
  use_compressed_ = declare_parameter<bool>("use_compressed_image", true);
  const std::string policy = declare_parameter<std::string>("sync_policy", "exact");
  approx_sync_ = policy == "approx" || policy == "approximate";
  sync_slop_ = declare_parameter<double>("sync_slop_seconds", 0.005);
  calibration_file_ = declare_parameter<std::string>("calibration_file", "");
  lens_terms_file_ = declare_parameter<std::string>("lens_terms_file", "");
  theta_max_ = declare_parameter<std::vector<double>>("lens_theta_max", {0.0, 0.0, 0.0, 0.0});
  fov_limit_deg_ = declare_parameter<double>("lens_fov_limit_deg", 103.0);
  body_from_calib_ = declare_parameter<std::vector<double>>("body_from_calib", std::vector<double>{});
  body_mask_dir_ = declare_parameter<std::string>("body_mask_dir", "");
  depth_mode_ = declare_parameter<std::string>("depth_mode", "refine");
  network_ = declare_parameter<std::string>("network", "f8");
  models_dir_ = declare_parameter<std::string>("models_dir", "");
  engine_path_ = declare_parameter<std::string>("engine_path", "");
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
  cloud_opt_.stride = static_cast<int>(declare_parameter<int>("point_stride", 1));
  cloud_opt_.keep_filled = declare_parameter<bool>("keep_filled_pixels", false);
  // The safe cloud (on by default since 2026-12-21): pixels measured without trust become points at the nearest continuation of
  // the trusted surfaces within safe_fill_radius window pixels (README "Safe cloud"). false: only trusted pixels give points.
  const bool safe_cloud = declare_parameter<bool>("safe_cloud", true);
  const int safe_radius = static_cast<int>(declare_parameter<int>("safe_fill_radius", 8));
  cloud_opt_.safe_fill_radius = safe_cloud ? std::max(1, safe_radius) : 0;
  debug_grid_ = declare_parameter<bool>("debug_grid", false);
  debug_every_ = std::max<int>(1, declare_parameter<int>("debug_grid_every", 3));
  verbose_ = declare_parameter<bool>("verbose", false);
  gpu_pre_ = declare_parameter<bool>("gpu_preprocessing", true);
  info_hfov_deg_ = declare_parameter<double>("camera_info_hfov_deg", 110.0);
  info_vfov_deg_ = declare_parameter<double>("camera_info_vfov_deg", 100.0);
  info_tilt_deg_ = declare_parameter<double>("camera_info_tilt_deg", 8.0);
  // The network on finer columns for all four pairs (README "Finer columns"): 2 = twice the column rate, 1 = the standard rate.
  // 0 (the default) = 2 with network f8 in the modes f7 and refine, else 1 (see Load()).
  columns_ = declare_parameter<double>("columns", 0.0);
  columns_grid_w_ = static_cast<int>(declare_parameter<int>("columns_grid_w", 0));
}

void DepthEstimation::Load() {
  if (topics_.size() != 4) throw std::runtime_error("input_image_topics must list exactly 4 topics (cam0..cam3 of the calibration)");
  if (theta_max_.size() != 4) throw std::runtime_error("lens_theta_max must have 4 values (0 = not used)");
  const std::string share = ament_index_cpp::get_package_share_directory("depth_estimation_ros2");
  if (calibration_file_.empty()) calibration_file_ = share + "/config/calibration/kalibr_imucam_chain.yaml";
  const std::string models = models_dir_.empty() ? share + "/models" : models_dir_;
  if (!F7Pipeline::KnownNetwork(network_)) throw std::runtime_error("network must be f7 or f8, not '" + network_ + "'");
  const bool own_engine = !engine_path_.empty();
  if (!own_engine) engine_path_ = models + "/" + F7Pipeline::EngineFileForMode(depth_mode_, network_);
  // columns: 0 = the default of the network and the mode: twice the column rate with f8 in the modes f7 and refine (the engine
  // <engine name>_c20.plan), else the standard rate: f7 has no weights for finer columns, refinement 4 runs at the standard rate,
  // and an engine given as engine_path is taken to be a standard one unless columns says otherwise.
  const bool columns_auto = columns_ == 0.0;
  if (columns_auto) columns_ = (!own_engine && network_ == "f8" && depth_mode_ != "refine4") ? 2.0 : 1.0;
  if (columns_ != 1.0) {
    if (columns_ != 1.5 && columns_ != 2.0) throw std::runtime_error("columns must be 1, 1.5 or 2 (0 = the default of the network and the mode)");
    if (depth_mode_ == "refine4") throw std::runtime_error("depth_mode refine4 does not run with finer columns: set columns:=1, or use refine or f7");
    if (!own_engine && network_ != "f8")
      throw std::runtime_error("finer columns need network f8 (" + network_ + " has no weights for them): set columns:=1 or network:=f8");
    if (columns_grid_w_ == 0) columns_grid_w_ = columns_ == 1.5 ? 384 : 512;
    if (!own_engine) engine_path_.insert(engine_path_.size() - 5, columns_ == 1.5 ? "_c15" : "_c20");
  }
  if (!refine_model_.empty() && refine_model_[0] != '/') refine_model_ = models + "/" + refine_model_;
  if (!refine_model2_.empty() && refine_model2_[0] != '/') refine_model2_ = models + "/" + refine_model2_;
  if (!protect_model_.empty() && protect_model_[0] != '/') protect_model_ = models + "/" + protect_model_;

  CalibOptions co;
  for (int k = 0; k < 4; ++k) co.theta_max[k] = theta_max_[k];
  co.fov_limit_deg = fov_limit_deg_;
  co.body_from_calib = body_from_calib_;
  co.lens_terms_file = lens_terms_file_;
  RCLCPP_INFO(get_logger(), "Calibration: %s%s", calibration_file_.c_str(), lens_terms_file_.empty() ? "" : (" + " + lens_terms_file_).c_str());
  rig_ = LoadRigCalibration(calibration_file_, co);

  std::array<cv::Mat, 4> keep;
  if (!body_mask_dir_.empty()) {
    for (int k = 0; k < 4; ++k) {
      const std::string p = body_mask_dir_ + "/cam" + std::to_string(k) + ".png";
      keep[k] = cv::imread(p, cv::IMREAD_GRAYSCALE);
      if (keep[k].empty()) throw std::runtime_error("body_mask_dir is set but " + p + " cannot be read");
      cv::threshold(keep[k], keep[k], 127, 255, cv::THRESH_BINARY);
    }
    RCLCPP_INFO(get_logger(), "Body masks: %s/cam{0..3}.png", body_mask_dir_.c_str());
  } else {
    RCLCPP_WARN(get_logger(), "No body masks (body_mask_dir is empty): parts of the drone visible to the cameras will appear as close points.");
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

  F7Pipeline::Options po;
  po.engine_path = engine_path_;
  po.refine_model = refine_model_;
  po.refine_model2 = refine_model2_;
  po.protect_model = protect_model_;
  po.protect_thr = static_cast<float>(protect_threshold_);
  po.disp_offset = static_cast<float>(disp_offset_);
  if (columns_ != 1.0) {
    po.hx = columns_;
    po.grid_w = columns_grid_w_;
    RCLCPP_INFO(get_logger(), "Columns: the network runs at %.1f x the column rate on pair windows of %d columns (%.0f deg)", columns_, columns_grid_w_,
                columns_grid_w_ / (2.2 * columns_));
  } else if (columns_auto) {
    RCLCPP_INFO(get_logger(), "Columns: the standard column rate (finer columns are the default only with network f8 in the modes f7 and refine)");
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
              depth_mode_ == "f7" ? "the network alone" : depth_mode_ == "refine" ? "network + refinement stage" : "network + refinement 4");
  if (own_engine)
    RCLCPP_INFO(get_logger(), "Network: the engine given as engine_path (%s); the parameter network is not used", engine_path_.c_str());
  else
    RCLCPP_INFO(get_logger(), "Network: %s (%s)", network_.c_str(),
                network_ == "f7" ? "round 19 weights, synthetic training only"
                                : columns_ != 1.0 ? "the weights trained for finer columns, round 36" : "round 35 weights, trained with real images");
  pipe_ = std::make_unique<F7Pipeline>(po, rig_);
  if (gpu_pre_) pipe_->EnableGpuPieces(rig_, keep);
  RCLCPP_INFO(get_logger(), "%s", pipe_->Describe().c_str());
  cloud_ = std::make_unique<CloudBuilder>(rig_);
  for (int i = 0; i < 3; ++i) free_pieces_.push_back(gpu_pre_ ? pipe_->AllocImages() : pipe_->AllocPieces());
  for (auto& v : xyz_) v.reserve(static_cast<size_t>(f7::kWinH) * f7::kWinW * 3);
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

void DepthEstimation::OnCompressed(int cam, const sensor_msgs::msg::CompressedImage::ConstSharedPtr& msg) {
  auto set = std::make_shared<ImageSet>();
  {
    std::lock_guard<std::mutex> lock(sync_mutex_);
    wait_compressed_[cam].push_back(msg);
    if (wait_compressed_[cam].size() > 6) wait_compressed_[cam].pop_front();
    if (!Match(wait_compressed_, Ns(msg->header.stamp), approx_sync_ ? static_cast<int64_t>(sync_slop_ * 1e9) : 0, &set->compressed)) return;
  }
  set->stamp = set->compressed[0]->header.stamp;
  Offer(std::move(set));
}

void DepthEstimation::OnRaw(int cam, const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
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
  set->received = now();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    std::lock_guard<std::mutex> slock(stat_mutex_);
    ++stat_.sets_in;
    if (newest_) ++stat_.dropped;  // the previous set was never picked up: the pipeline is slower than the cameras
    newest_ = std::move(set);
  }
  cv_set_.notify_one();
}

// Decodes / converts the four images of a set into buf: the page-locked image buffer of the GPU preprocessing ([4, H, W, 3] BGR), or, with
// gpu_preprocessing off, the RGBA pieces made on the CPU.
bool DepthEstimation::Prepare(const ImageSet& set, uint8_t* buf) {
  std::array<std::future<std::string>, 4> fut;
  const int W = gpu_pre_ ? pipe_->image_width() : 0, H = gpu_pre_ ? pipe_->image_height() : 0;
  const size_t step = gpu_pre_ ? static_cast<size_t>(H) * W * 3 : PiecePreprocessor::PieceBytes();
  for (int k = 0; k < 4; ++k) {
    fut[k] = std::async(std::launch::async, [&, k]() -> std::string {
      try {
        cv::Mat img;
        auto enc = PiecePreprocessor::Encoding::kBgr;
        cv::Mat dst = gpu_pre_ ? cv::Mat(H, W, CV_8UC3, buf + k * step) : cv::Mat();
        if (set.compressed[k]) {
          const auto& d = set.compressed[k]->data;
          const cv::Mat raw(1, static_cast<int>(d.size()), CV_8UC1, const_cast<uint8_t*>(d.data()));
          if (gpu_pre_) {
            uint8_t* const target = dst.data;
            cv::imdecode(raw, cv::IMREAD_COLOR, &dst);  // decodes in place when the size matches
            if (dst.empty()) return "cannot decode the compressed image";
            if (dst.data != target)
              return "image is " + std::to_string(dst.cols) + " x " + std::to_string(dst.rows) + ", the calibration says " + std::to_string(W) +
                     " x " + std::to_string(H);
            return "";
          }
          img = cv::imdecode(raw, cv::IMREAD_COLOR);
          if (img.empty()) return "cannot decode the compressed image";
        } else {
          const auto& m = *set.raw[k];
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
          img = cv::Mat(static_cast<int>(m.height), static_cast<int>(m.width), type, const_cast<uint8_t*>(m.data.data()), m.step);
          if (gpu_pre_) {
            if (img.cols != W || img.rows != H)
              return "image is " + std::to_string(img.cols) + " x " + std::to_string(img.rows) + ", the calibration says " + std::to_string(W) +
                     " x " + std::to_string(H);
            if (enc == PiecePreprocessor::Encoding::kBgr) img.copyTo(dst);
            else cv::cvtColor(img, dst, enc == PiecePreprocessor::Encoding::kRgb ? cv::COLOR_RGB2BGR : cv::COLOR_GRAY2BGR);
            return "";
          }
        }
        pre_->Run(k, img, enc, buf + k * step);
        return "";
      } catch (const std::exception& e) {
        return e.what();
      }
    });
  }
  bool ok = true;
  for (int k = 0; k < 4; ++k) {
    const std::string err = fut[k].get();
    if (!err.empty()) {
      ok = false;
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "cam%d (%s): %s", k, topics_[k].c_str(), err.c_str());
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
      cv_set_.wait(lock, [&] { return stop_ || (newest_ && !free_pieces_.empty()); });
      if (stop_) return;
      set = std::move(newest_);
      newest_.reset();
      pieces = free_pieces_.back();
      free_pieces_.pop_back();
    }
    const auto t0 = Clock::now();
    const bool ok = Prepare(*set, pieces);
    const double ms = MsSince(t0);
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
      out = gpu_pre_ ? pipe_->RunImages(in.pieces, true, &tm) : pipe_->Run(in.pieces, &tm);
      ok = true;
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "pipeline: %s", e.what());
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      free_pieces_.push_back(in.pieces);
    }
    cv_set_.notify_one();
    if (!ok) continue;
    // hand the result to the publishing thread (copied: the pipeline overwrites its output buffers on the next set), so that the GPU
    // starts on the next set at once
    {
      std::lock_guard<std::mutex> lock(pub_mutex_);
      if (pub_has_next_) {
        std::lock_guard<std::mutex> slock(stat_mutex_);
        ++stat_.dropped;
      }
      const size_t n = F7Pipeline::kWinPixels;
      pub_next_.in = in;
      pub_next_.tm = tm;
      pub_next_.q.assign(out.q, out.q + n);
      pub_next_.state.assign(out.state, out.state + n);
      pub_next_.trust.assign(out.trust, out.trust + n);
      pub_has_next_ = true;
    }
    cv_pub_.notify_one();
  }
}

void DepthEstimation::PublishLoop() {
  Result cur;
  while (!stop_) {
    {
      std::unique_lock<std::mutex> lock(pub_mutex_);
      cv_pub_.wait(lock, [&] { return stop_ || pub_has_next_; });
      if (stop_) return;
      std::swap(cur, pub_next_);
      pub_has_next_ = false;
    }
    try {
      Publish(cur.in, F7Pipeline::Output{cur.q.data(), cur.state.data(), cur.trust.data()}, cur.tm);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "publish: %s", e.what());
    }
  }
}

void DepthEstimation::Publish(const Prepared& in, const F7Pipeline::Output& out, const F7Timing& tm) {
  const auto t0 = Clock::now();
  size_t total = 0;
  cloud_->PrepareSafe(out, cloud_opt_);   // safe cloud: the four windows in four threads (no-op when it is off)
  const bool want_safe = pub_safe_ && pub_safe_->get_subscription_count() > 0;
  safe_xyz_.clear();
  for (int k = 0; k < 4; ++k) {
    xyz_[k].clear();
    total += cloud_->Append(k, out, cloud_opt_, &xyz_[k], want_safe ? &safe_xyz_ : nullptr);
  }
  if (want_safe) {
    auto msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
    FillCloud(*msg, in.stamp, frame_id_, safe_xyz_.size() / 3);
    std::memcpy(msg->data.data(), safe_xyz_.data(), safe_xyz_.size() * sizeof(float));
    pub_safe_->publish(std::move(msg));
  }
  if (pub_combined_) {
    auto msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
    FillCloud(*msg, in.stamp, frame_id_, total);
    size_t off = 0;
    for (int k = 0; k < 4; ++k) {
      std::memcpy(msg->data.data() + off, xyz_[k].data(), xyz_[k].size() * sizeof(float));
      off += xyz_[k].size() * sizeof(float);
    }
    pub_combined_->publish(std::move(msg));
  }
  if (publish_cameras_) {
    for (int k = 0; k < 4; ++k) {
      if (pub_camera_[k]->get_subscription_count() == 0) continue;
      auto msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
      FillCloud(*msg, in.stamp, frame_id_, xyz_[k].size() / 3);
      std::memcpy(msg->data.data(), xyz_[k].data(), xyz_[k].size() * sizeof(float));
      pub_camera_[k]->publish(std::move(msg));
    }
  }
  ++frame_count_;
  if (pub_debug_ && frame_count_ % debug_every_ == 0 && pub_debug_->get_subscription_count() > 0) PublishDebug(in.stamp, out);
  const rclcpp::Time t_pub = now();
  const double latency = (t_pub - rclcpp::Time(in.stamp, get_clock()->get_clock_type())).seconds() * 1e3;
  const double internal = (t_pub - in.received).seconds() * 1e3;
  std::lock_guard<std::mutex> lock(stat_mutex_);
  ++stat_.sets_out;
  stat_.points += total;
  stat_.prep_ms += in.prep_ms;
  stat_.gpu_ms += tm.total_ms;
  stat_.post_ms += MsSince(t0);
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

void DepthEstimation::OnCameraInfo(const std::shared_ptr<depth_estimation_ros2::srv::GetCameraInfo::Request>,
                                   std::shared_ptr<depth_estimation_ros2::srv::GetCameraInfo::Response> res) {
  // One entry per camera window: where it sits in the point-cloud frame and the cone in which the node measures depth.
  // Axes as for a pinhole camera: z along the window centre, x to the right, y down.
  const double tilt = info_tilt_deg_ * f7::kPi / 180;
  for (int k = 0; k < 4; ++k) {
    const CameraCalib& c = rig_.cam[k];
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
    info.camera_id = "window_cam_" + std::to_string(k);
    info.pose.position.x = c.C[0]; info.pose.position.y = c.C[1]; info.pose.position.z = c.C[2];
    info.pose.orientation.w = qw; info.pose.orientation.x = qx; info.pose.orientation.y = qy; info.pose.orientation.z = qz;
    info.hfov_radians = info_hfov_deg_ * f7::kPi / 180;
    info.vfov_radians = info_vfov_deg_ * f7::kPi / 180;
    res->cameras.push_back(info);
  }
}

void DepthEstimation::Report() {
  Stat s;
  {
    std::lock_guard<std::mutex> lock(stat_mutex_);
    s = stat_;
    stat_ = Stat();
  }
  if (s.sets_in == 0) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 30000, "No complete image set in the last 5 s on %s ... (%s stamps required)", topics_[0].c_str(),
                         approx_sync_ ? "approximately equal" : "identical");
    return;
  }
  if (!verbose_ || s.sets_out == 0) return;
  const double n = static_cast<double>(s.sets_out);
  RCLCPP_INFO(get_logger(),
              "%.1f Hz out (%.1f Hz in, %lu dropped, %lu bad); per set: decode%s %.1f ms, GPU %.1f ms, cloud + publish %.1f ms; "
              "from the arrival of the 4th image to the published cloud %.0f ms (max %.0f); from the image stamp %.0f ms (max %.0f); %.0f points",
              n / 5.0, s.sets_in / 5.0, static_cast<unsigned long>(s.dropped), static_cast<unsigned long>(s.bad), gpu_pre_ ? "" : " + pieces",
              s.prep_ms / n, s.gpu_ms / n,
              s.post_ms / n, s.internal_ms / n, s.internal_max_ms, s.latency_ms / n, s.latency_max_ms, s.points / n);
}

}  // namespace depth_estimation
