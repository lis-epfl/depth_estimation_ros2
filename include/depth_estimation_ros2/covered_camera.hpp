// A camera whose picture shows NOTHING (a covered lens, no light: "black" below) measures nothing, but the network answers all the same: a few trusted and many uncertain readings
// close to the drone. As points they wall the drone in: its own place in the map is blocked and the planner finds no way. Without them the cloud has no point on that side, and a map
// builder that clears every direction without a point takes the whole blind half around the drone for free space within half a second. So, while a picture is black,
//   1. the readings of the two pairs that use the camera are left out (every direction within 77 degrees of its axis), and in the border zone up to 95 degrees, where the network
//      smears them into the healthy pairs, only trusted readings farther than 1 m stay;
//   2. these directions get KEEP POINTS: single points close to the drone, on two shells, spaced so that every voxel on the way gets 1 to 9 of them. They end the clearing ray
//      before it reaches the map, and they mark nothing (an obstacle is marked from 10 points on). The map keeps what it knew on that side.
// A picture that is called black by mistake (a blank wall over the whole view) costs its readings, but nothing is cleared on that side.
// The pictures do not show everything: a fogged lens and noise in the dark have contrast, and with them the network measures nothing either. It says so itself. So the second sign is
// its trust: a PAIR of neighbouring cameras of which less than kShare of the pixels are trusted is "weak" (in flight at least half are, with a fogged lens less than a twentieth). A healthy pair in front of nothing but blank walls can be weak too, and there its uncertain readings are all that marks the wall. So only what
// blocks the drone's own place goes: uncertain readings nearer than kNear and trusted ones nearer than kClose, in the pair's sector and kSide beside it; and it gets keep points.
// While no picture is black and no pair weak, State() returns its argument and Points() adds nothing: the same cloud, bit for bit.
#ifndef DEPTH_ESTIMATION_ROS2_COVERED_CAMERA_HPP_
#define DEPTH_ESTIMATION_ROS2_COVERED_CAMERA_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "depth_estimation_ros2/rig_calibration.hpp"
#include "depth_estimation_ros2/sure_or_safe.hpp"
#include "depth_estimation_ros2/view_cones.hpp"

namespace depth_estimation {

class CoveredCamera {
 public:
  // views: what get_camera_info reports (the map builder casts its rays inside these cones, each one from the first cone that holds its direction).
  // keep: the body masks (nullptr: none), as for BuildPieceTable. voxel: voxel size of the map builder [m].
  void Init(const RigCalib& rig, const std::vector<ViewCone>& views, const std::array<const uint8_t*, 4>& keep, double voxel) {
    for (int k = 0; k < 4; ++k) {
      azimuth_[k] = rig.cam[k].azimuth;
      double gap = 2 * f7::kPi;                                        // pair k: camera k and the next one counter-clockwise
      second_[k] = k;
      for (int b = 0; b < 4; ++b) {
        double g = std::fmod(rig.cam[b].azimuth - rig.cam[k].azimuth, 2 * f7::kPi);
        if (g <= 0) g += 2 * f7::kPi;
        if (b != k && g < gap) { gap = g; second_[k] = b; }
      }
      middle_[k] = rig.cam[k].azimuth + gap / 2;
      half_[k] = gap / 2 - 13 * f7::kPi / 180;                         // nearer than 13 degrees to a camera's axis the next pair measures too
      const PieceTable t = BuildPieceTable(rig.cam[k], keep[k]);       // the pixels that the network reads
      at_[k].clear();
      for (int r = kStep / 2; r < f7::kPieceH; r += kStep)
        for (int c = kStep / 2; c < f7::kPieceW; c += kStep) {
          const size_t i = static_cast<size_t>(r) * f7::kPieceW + c;
          if (t.ok[i]) at_[k].push_back((static_cast<size_t>(t.map_y[i]) & ~size_t{3}) * rig.cam[k].width + (static_cast<size_t>(t.map_x[i]) & ~size_t{3}));
        }
    }
    xyz_.clear();
    az_.clear();
    const double rad = f7::kPi / 180, spacing = 0.525 * voxel;
    std::vector<std::array<double, 9>> frame;                          // x, y, z axes of the views as get_camera_info reports them
    for (const ViewCone& v : views) {
      const double ca = std::cos(v.azimuth), sa = std::sin(v.azimuth), ct = std::cos(v.tilt_deg * rad), st = std::sin(v.tilt_deg * rad);
      const double z[3] = {ct * ca, ct * sa, st}, x[3] = {sa, -ca, 0};
      frame.push_back({x[0], x[1], x[2], z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0], z[0], z[1], z[2]});
    }
    const auto inside = [&](size_t j, const double* d, double more_deg) {   // the map builder's own test of a direction
      const auto& f = frame[j];
      const double dx = d[0] * f[0] + d[1] * f[1] + d[2] * f[2], dy = d[0] * f[3] + d[1] * f[4] + d[2] * f[5], dz = d[0] * f[6] + d[1] * f[7] + d[2] * f[8];
      return dz > std::cos((views[j].vfov_deg / 2 + more_deg) * rad) * std::sqrt(dy * dy + dz * dz) && dz > std::cos((views[j].hfov_deg / 2 + more_deg) * rad) * std::sqrt(dx * dx + dz * dz);
    };
    for (const double radius : {0.45, 0.45 + voxel}) {
      const int n = static_cast<int>(std::lround(4 * f7::kPi * radius * radius / (spacing * spacing)));
      for (int i = 0; i < n; ++i) {                                    // evenly spread directions (golden angle)
        const double z = 1 - 2 * (i + 0.5) / n, a = f7::kPi * (1 + std::sqrt(5.0)) * (i + 0.5), s = std::sqrt(std::max(0.0, 1 - z * z)), d[3] = {s * std::cos(a), s * std::sin(a), z};
        for (size_t j = 0; j < views.size(); ++j) {
          bool take = inside(j, d, 3);
          for (size_t m = 0; m < j && take; ++m) take = !inside(m, d, -3);
          if (!take) continue;
          for (int b = 0; b < 3; ++b) xyz_.push_back(static_cast<float>(views[j].centre[b] + radius * d[b]));
          az_.push_back(std::atan2(d[1], d[0]));
        }
      }
    }
  }

  // With fast_decode only a part of an image is decoded (read[camera][block of 16 x 16 pixels], F7Pipeline::ReadBlocks); the rest keeps what stood there before, black after the
  // start. 2 to 4 % of the places lie there, enough to decide a 2 % quantile: a covered lens would pass for a healthy picture. So they are not looked at.
  void Only(int width, const std::vector<std::vector<uint8_t>>& read) {
    const size_t W = width, BW = (W + 15) / 16;
    for (int k = 0; k < 4; ++k)
      at_[k].erase(std::remove_if(at_[k].begin(), at_[k].end(), [&](size_t i) { return !read[k][i / W / 16 * BW + i % W / 16]; }), at_[k].end());
  }

  // Bit k: the picture of camera k shows NOTHING: a covered lens or no light (it need not be black: a camera that sets its own gain turns the dark into grey noise). The
  // measure is the difference between the 2 % brightest and the 2 % darkest places among those that the network reads (Contrast()); below kNothing of 255 there is nothing to match.
  // (Real pictures darkened to 1/16 have 10 to 13, and the network still trusts three quarters of its pixels with them; darkened to 1/24 7 to 9 and half; a covered lens 1.)
  // images: the four decoded images one behind the other [4, height, width, channels].
  static constexpr int kNothing = 10;
  unsigned Black(const uint8_t* images, int width, int height, int channels) const {
    unsigned black = 0;
    for (int k = 0; k < 4; ++k)
      if (!at_[k].empty() && Contrast(images + static_cast<size_t>(k) * height * width * channels, k, width, channels) < kNothing) black |= 1u << k;
    return black;
  }
  // Means of 4 x 4 pixels (green; inside one 8 x 8 block of a JPEG picture) at every kStep-th pixel that the network reads: 98 % quantile - 2 % quantile
  static constexpr int kStep = 32;
  int Contrast(const uint8_t* img, int k, int width, int channels) const {
    std::array<int, 256> count{};
    for (const size_t i : at_[k]) {
      int sum = 0;
      for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) sum += img[(i + static_cast<size_t>(r) * width + c) * channels + (channels >= 3 ? 1 : 0)];
      ++count[sum / 16];
    }
    const size_t few = at_[k].size() / 50;
    size_t n = 0;
    int low = 0, high = 255;
    while (low < 255 && (n += count[low]) <= few) ++low;
    n = 0;
    while (high > 0 && (n += count[high]) <= few) --high;
    return std::max(0, high - low);
  }

  // Bit p: pair p (camera p and second(p)) is weak; pairs with a black camera are not named again. share: trusted share of the pixels of every pair's sector.
  // Every 4th pixel in both directions.
  static constexpr float kShare = 0.10f;
  unsigned Weak(const uint8_t* state, const float* trust, unsigned black, std::array<float, 4>* share) const {
    unsigned weak = 0;
    for (int p = 0; p < 4; ++p) {
      int all = 0, good = 0;
      for (int k = 0; k < 4; ++k)
        for (int c = 2; c < f7::kWinW; c += 4) {
          if (!InPair(Azimuth(k, c), 1u << p, 0)) continue;
          for (int r = 2; r < f7::kWinH; r += 4) {
            const size_t i = (static_cast<size_t>(k) * f7::kWinH + r) * f7::kWinW + c;
            ++all;
            good += state[i] == 1 && trust[i] >= kTrust;
          }
        }
      (*share)[p] = all ? static_cast<float>(good) / static_cast<float>(all) : 1.f;
      if ((*share)[p] < kShare && !(black >> p & 1u) && !(black >> second_[p] & 1u)) weak |= 1u << p;
    }
    return weak;
  }
  int second(int pair) const { return second_[pair]; }

  // The state [4, kWinH, kWinW] of a set without the readings that the black cameras and the weak pairs do not give (valid until the next call). q, state, trust: the pipeline's output.
  // sure_rule: an uncertain pixel gives a stop at its safe value (sure_or_safe.hpp), so that is what must not come close: with the keep points it would fill a voxel and mark it.
  const uint8_t* State(const float* q, const uint8_t* state, const float* trust, unsigned black, unsigned weak = 0, bool sure_rule = false) {
    if (!black && !weak) return state;
    const int H = f7::kWinH, W = f7::kWinW;
    const float near_q = static_cast<float>(f7::kK / kNear), close_q = static_cast<float>(f7::kK / kClose);
    state_.assign(state, state + static_cast<size_t>(4) * H * W);
    for (int k = 0; k < 4; ++k)
      for (int c = 0; c < W; ++c) {
        const double az = Azimuth(k, c);
        const bool side = Blind(az, black, kBorder), pair = Blind(az, black, kPair), few = InPair(az, weak, kSide);
        if (!side && !few) continue;
        for (int r = 0; r < H; ++r) {
          const size_t i = (static_cast<size_t>(k) * H + r) * W + c;
          const bool sure = state[i] == 1 && trust[i] >= kTrust;
          const float at = sure || !sure_rule ? q[i] : q[i] / SafeRatio(state[i], trust[i]);
          if (side && (pair || !sure || !(at <= near_q))) state_[i] = 0;
          if (few && !(at <= (sure ? close_q : near_q))) state_[i] = 0;
        }
      }
    return state_.data();
  }

  size_t most() const { return az_.size(); }      // keep points of all directions
  // Writes the keep points (x, y, z) of the blind directions to xyz, at most `most` of them; returns their number.
  size_t Points(unsigned black, unsigned weak, float* xyz, size_t most) const {
    size_t n = 0;
    if (black || weak)
      for (size_t i = 0; i < az_.size() && n < most; ++i)
        if (Blind(az_[i], black, kBorder + 3) || InPair(az_[i], weak, kSide + 3)) std::copy_n(&xyz_[3 * i], 3, xyz + 3 * n++);
    return n;
  }

 private:
  static constexpr double kPair = 77;             // [deg from the camera's axis] what its two pairs measure: nothing of it stays
  static constexpr double kBorder = 95;           // up to here the network carries the false readings over into the healthy pairs: only trusted ones (kTrust) farther than kNear stay
  static constexpr double kSide = 18;             // the same border, from a pair's sector on
  static constexpr double kNear = 1.0, kClose = 0.7;   // [m]
  static constexpr float kTrust = 0.7f;
  double Azimuth(int k, int c) const { return azimuth_[k] - (c - (f7::kWinW - 1) / 2.0) / f7::kPxd * f7::kPi / 180; }   // of column c of window k
  bool InPair(double azimuth, unsigned pairs, double more_deg) const {
    for (int p = 0; p < 4; ++p)
      if ((pairs >> p & 1u) && std::fabs(std::remainder(azimuth - middle_[p], 2 * f7::kPi)) < half_[p] + more_deg * f7::kPi / 180) return true;
    return false;
  }
  bool Blind(double azimuth, unsigned black, double reach_deg) const {
    for (int k = 0; k < 4; ++k)
      if ((black >> k & 1u) && std::fabs(std::remainder(azimuth - azimuth_[k], 2 * f7::kPi)) < reach_deg * f7::kPi / 180) return true;
    return false;
  }
  std::array<double, 4> azimuth_{}, middle_{}, half_{};
  std::array<int, 4> second_{};
  std::array<std::vector<size_t>, 4> at_;         // Contrast(): the first pixel of the 4 x 4 pixels to look at
  std::vector<float> xyz_;                        // keep points of all directions, body frame
  std::vector<double> az_;                        // and their azimuths
  std::vector<uint8_t> state_;
};

}  // namespace depth_estimation

#endif  // DEPTH_ESTIMATION_ROS2_COVERED_CAMERA_HPP_
