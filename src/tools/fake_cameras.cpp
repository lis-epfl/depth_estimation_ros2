// fake_cameras: publishes JPEG files as the four camera topics, for bench tests without cameras.
//
//   ros2 run depth_estimation_ros2 fake_cameras cam0.jpg cam1.jpg cam2.jpg cam3.jpg [more sets ...] [--rate 30] [--prefix /oak_ffc_4p_driver_node]
//                                              [--raw bgr8|rgb8|mono8]
//
// Publishes <prefix>/CAM_A..CAM_D/compressed (sensor_msgs/CompressedImage, the bytes of the files as they are) with one common stamp per
// set, like the OAK FFC 4P driver; with --raw, decoded images on <prefix>/CAM_A..CAM_D/image_raw (sensor_msgs/Image) instead.
// Several sets (8, 12, ... files) are cycled.
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <chrono>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  const std::vector<std::string> args = rclcpp::remove_ros_arguments(argc, argv);
  double rate = 30.0;
  std::string prefix = "/oak_ffc_4p_driver_node", raw;
  std::vector<std::string> files;
  for (size_t i = 1; i < args.size(); ++i) {
    if (args[i] == "--rate" && i + 1 < args.size()) {
      rate = std::stod(args[++i]);
    } else if (args[i] == "--prefix" && i + 1 < args.size()) {
      prefix = args[++i];
    } else if (args[i] == "--raw" && i + 1 < args.size()) {
      raw = args[++i];
    } else {
      files.push_back(args[i]);
    }
  }
  if (files.empty() || files.size() % 4 != 0) {
    fprintf(stderr, "give 4 files per set (cam0 cam1 cam2 cam3)\n");
    return 1;
  }
  std::vector<std::vector<uint8_t>> data;
  for (const auto& f : files) {
    std::ifstream in(f, std::ios::binary);
    if (!in) {
      fprintf(stderr, "cannot read %s\n", f.c_str());
      return 1;
    }
    data.emplace_back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  }
  auto node = std::make_shared<rclcpp::Node>("fake_cameras");
  const auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable();
  std::vector<rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr> pubs;
  std::vector<rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr> raw_pubs;
  std::vector<sensor_msgs::msg::Image> raw_imgs;
  if (raw.empty()) {
    for (const char* c : {"A", "B", "C", "D"})
      pubs.push_back(node->create_publisher<sensor_msgs::msg::CompressedImage>(prefix + "/CAM_" + c + "/compressed", qos));
  } else {
    if (raw != "bgr8" && raw != "rgb8" && raw != "mono8") {
      fprintf(stderr, "--raw must be bgr8, rgb8 or mono8\n");
      return 1;
    }
    for (const char* c : {"A", "B", "C", "D"})
      raw_pubs.push_back(node->create_publisher<sensor_msgs::msg::Image>(prefix + "/CAM_" + c + "/image_raw", qos));
    for (const auto& d : data) {
      cv::Mat im = cv::imdecode(d, cv::IMREAD_COLOR);
      if (raw == "rgb8") cv::cvtColor(im, im, cv::COLOR_BGR2RGB);
      if (raw == "mono8") cv::cvtColor(im, im, cv::COLOR_BGR2GRAY);
      sensor_msgs::msg::Image m;
      m.height = im.rows;
      m.width = im.cols;
      m.encoding = raw;
      m.step = static_cast<uint32_t>(im.step);
      m.data.assign(im.data, im.data + im.total() * im.elemSize());
      raw_imgs.push_back(std::move(m));
    }
  }
  size_t i = 0;
  const size_t nsets = data.size() / 4;
  auto timer = node->create_wall_timer(std::chrono::duration<double>(1.0 / rate), [&]() {
    const size_t s = i++ % nsets;
    const auto stamp = node->now();
    for (int k = 0; k < 4; ++k) {
      if (raw.empty()) {
        auto m = std::make_unique<sensor_msgs::msg::CompressedImage>();
        m->header.stamp = stamp;
        m->header.frame_id = "depth ai";
        m->format = "jpeg";
        m->data = data[4 * s + k];
        pubs[k]->publish(std::move(m));
      } else {
        auto m = std::make_unique<sensor_msgs::msg::Image>(raw_imgs[4 * s + k]);
        m->header.stamp = stamp;
        m->header.frame_id = "depth ai";
        raw_pubs[k]->publish(std::move(m));
      }
    }
  });
  RCLCPP_INFO(node->get_logger(), "publishing %zu set(s) at %g Hz on %s/CAM_A..D/%s", nsets, rate, prefix.c_str(), raw.empty() ? "compressed" : "image_raw");
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
