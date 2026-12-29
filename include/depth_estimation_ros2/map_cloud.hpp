// The cloud for a map of voxels: which points MARK an obstacle and which only END a ray is decided per VOXEL OF THE MAP.
//
// A map builder that counts points per voxel (the fleet's, since December 2026: voxels of 0.1 m aligned to its world frame, a voxel with a point ends the clearing rays of that
// cloud, a voxel with min_points_per_voxel = 2 or more points is "seen occupied") cannot tell a reading from a point that is only there because the network is unsure. Thinned in
// cells of the drone's own frame, two such points still fall into one voxel of the map now and then, and the voxel counts as an obstacle. So, with the drone's pose for the cloud's
// stamp, the points are sorted into the map's own voxels here:
//   a voxel with at least min_points readings that may mark   -> all its readings, as before
//   any other voxel that holds something (one reading alone, the stop of an uncertain pixel, a reading inside another drone's zone)   -> exactly ONE point, at the voxel's centre
// The map then marks a voxel exactly where the readings alone would, and every voxel that must not be cleared has its point. A voxel with one point is never cleared and never
// marked by the map builder: such a point can keep a real obstacle from being marked for a moment, it can never open one.
//
// ANOTHER DRONE'S ZONE: readings near a drone whose place is known (its pose on /tf) do not mark. What the network reads of a drone lies within 0.2 m of the line of sight through
// its centre, but along that line the range noise of a small body grows with the square of its distance (18 px m of disparity: 0.35 m is 0.39 px at 4 m, 0.25 px at 5 m). So the
// zone is a tube around the line of sight: zone_side to the side, zone_along + zone_d2 * d^2 in front of and behind the drone's place (d = its distance).
//
// A READING NEXT TO A VOXEL'S FACE is moved into its voxel by up to `margin` (0.5 mm): the map builder computes the voxel again, in float arithmetic and with its own copy of the pose,
// and a reading that it puts into the neighbouring voxel would make two points there together with that voxel's single point.
//
// Outside the part of the map around the drone (half_xy, half_z) nothing is sorted: readings stay, stops are thinned in cells of the drone's frame as before.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace depth_estimation {

struct MapPose {       // the cloud's frame in the map's frame at the cloud's stamp: p_map = R p + t (R row by row)
  double R[9];
  double t[3];
};

struct MapCloudOptions {
  double voxel = 0.1;            // [m] the map's voxels; its grid is aligned to multiples of this in its own frame
  int min_points = 2;            // the map calls a voxel "seen occupied" from so many points of one cloud on
  double half_xy = 5.3;          // [m] the part of the map around the drone that is sorted per voxel (the fleet's window: 10 x 10 x 4 m around the drone)
  double half_z = 2.3;
  double zone_side = 0.35;       // [m] another drone's zone: this far from the line of sight through its place ...
  double zone_along = 0.35;      // ... and this far in front of and behind its place along that line,
  double zone_d2 = 0.05;         // plus this times the square of its distance [1/m]
  double margin = 0.0005;        // [m] a reading keeps at least this far from the faces of its voxel
};

class MapCloud {
 public:
  struct Span {
    const float* xyz;
    size_t n;
  };
  struct Stats {
    size_t readings = 0;         // readings that came in
    size_t marking = 0;          // of them written as they are, in voxels with min_points or more (or outside the sorted part)
    size_t in_zone = 0;          // readings inside another drone's zone
    size_t stops_in = 0;         // stop candidates that came in
    size_t single = 0;           // voxels that got their one point
    size_t outside = 0;          // points outside the sorted part of the map
  };

  // readings: the points that may mark, in n_spans pieces; stops: the points that only end rays (all of them, not thinned); zones: the other drones' places in the map's frame.
  // Writes x y z (float32, the cloud's frame) to out, which needs room for all readings and all stops; returns the number of points.
  size_t Run(const Span* readings, int n_spans, const float* stops, size_t n_stops, const MapPose& pose, const double (*zones)[3], int n_zones, const MapCloudOptions& opt, float* out,
             Stats* stats = nullptr) {
    Stats st;
    const double inv = 1.0 / opt.voxel;
    const int hx = static_cast<int>(std::ceil(opt.half_xy * inv)), hz = static_cast<int>(std::ceil(opt.half_z * inv));
    nx_ = 2 * hx + 1;
    nz_ = 2 * hz + 1;
    const size_t cells = static_cast<size_t>(nx_) * nx_ * nz_;
    usable_ = Near(pose.t) && cells <= kMostCells;                              // (a pose that is no number or 10,000 km away, or more voxels than Fit() leaves: nothing is sorted, the cloud stays as it comes)
    if (!usable_) {
    } else if (count_.size() != cells) {
      count_.assign(cells, 0);
      state_.assign(cells, 0);
    } else {
      std::memset(count_.data(), 0, cells);
      std::memset(state_.data(), 0, cells);
    }
    for (int a = 0; a < 3; ++a) base_[a] = usable_ ? static_cast<long>(std::floor(pose.t[a] * inv)) - (a < 2 ? hx : hz) : 0;
    size_t total = 0;
    for (int s = 0; s < n_spans; ++s) total += readings[s].n;
    st.readings = total;
    st.stops_in = n_stops;
    if (where_.size() < total + n_stops) where_.resize(total + n_stops);
    if (edge_.size() < total) edge_.resize(total);
    const double e = std::min(0.25, std::max(0.0, opt.margin * inv));          // the margin in voxels
    // the zones: line of sight from the cloud's origin, half length along it, and the square of the farthest a zone point can be from the drone's place
    struct Zone {
      double c[3], los[3], along, far2;
    };
    Zone zone[kMostZones];
    const int nz = std::min(n_zones, static_cast<int>(kMostZones));
    for (int k = 0; k < nz; ++k) {
      Zone& z = zone[k];
      double d2 = 0;
      for (int a = 0; a < 3; ++a) {
        z.c[a] = zones[k][a];
        z.los[a] = zones[k][a] - pose.t[a];
        d2 += z.los[a] * z.los[a];
      }
      const double d = std::sqrt(d2);
      for (int a = 0; a < 3; ++a) z.los[a] = d > 1e-6 ? z.los[a] / d : 0.0;
      z.along = opt.zone_along + opt.zone_d2 * d2;
      z.far2 = z.along * z.along + opt.zone_side * opt.zone_side;
    }
    const double side2 = opt.zone_side * opt.zone_side;
    const double* R = pose.R;
    const double* t = pose.t;
    // 1. every reading: its voxel, or -1 outside the sorted part; inside a drone's zone it becomes a stop (kept as -(voxel) - 2)
    size_t at = 0;
    for (int s = 0; s < n_spans; ++s) {
      const float* p = readings[s].xyz;
      for (size_t i = 0; i < readings[s].n; ++i, p += 3, ++at) {
        const double w[3] = {R[0] * p[0] + R[1] * p[1] + R[2] * p[2] + t[0], R[3] * p[0] + R[4] * p[1] + R[5] * p[2] + t[1], R[6] * p[0] + R[7] * p[1] + R[8] * p[2] + t[2]};
        const long v = Voxel(w, inv);
        if (v < 0) {
          where_[at] = -1;
          continue;
        }
        const double f[3] = {w[0] * inv - std::floor(w[0] * inv), w[1] * inv - std::floor(w[1] * inv), w[2] * inv - std::floor(w[2] * inv)};
        edge_[at] = f[0] < e || f[0] > 1 - e || f[1] < e || f[1] > 1 - e || f[2] < e || f[2] > 1 - e;
        bool in_zone = false;
        for (int k = 0; k < nz && !in_zone; ++k) {
          const Zone& z = zone[k];
          const double r[3] = {w[0] - z.c[0], w[1] - z.c[1], w[2] - z.c[2]};
          const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
          if (r2 >= z.far2) continue;
          const double al = r[0] * z.los[0] + r[1] * z.los[1] + r[2] * z.los[2];
          in_zone = std::fabs(al) < z.along && r2 - al * al < side2;
        }
        if (in_zone) {
          state_[v] |= 1;
          where_[at] = static_cast<int32_t>(-v - 2);
          ++st.in_zone;
        } else {
          if (count_[v] < 255) ++count_[v];
          where_[at] = static_cast<int32_t>(v);
        }
      }
    }
    // 2. the readings of the voxels that have enough of them, and of the space outside; the others ask for their voxel's one point
    float* o = out;
    at = 0;
    for (int s = 0; s < n_spans; ++s) {
      const float* p = readings[s].xyz;
      for (size_t i = 0; i < readings[s].n; ++i, p += 3, ++at) {
        const int32_t v = where_[at];
        if (v == -1) {
          ++st.outside;
        } else if (v < -1 || count_[v] < opt.min_points) {
          if (v >= 0) state_[v] |= 1;
          continue;
        } else if (edge_[at]) {                                                 // next to a face of its voxel: into the voxel by the margin
          double w[3] = {R[0] * p[0] + R[1] * p[1] + R[2] * p[2] + t[0], R[3] * p[0] + R[4] * p[1] + R[5] * p[2] + t[1], R[6] * p[0] + R[7] * p[1] + R[8] * p[2] + t[2]};
          for (int a = 0; a < 3; ++a) {
            const double lo = std::floor(w[a] * inv);
            w[a] = (lo + std::min(1 - e, std::max(e, w[a] * inv - lo))) * opt.voxel - t[a];
          }
          o[0] = static_cast<float>(R[0] * w[0] + R[3] * w[1] + R[6] * w[2]);
          o[1] = static_cast<float>(R[1] * w[0] + R[4] * w[1] + R[7] * w[2]);
          o[2] = static_cast<float>(R[2] * w[0] + R[5] * w[1] + R[8] * w[2]);
          o += 3;
          continue;
        }
        o[0] = p[0];
        o[1] = p[1];
        o[2] = p[2];
        o += 3;
      }
    }
    st.marking = static_cast<size_t>(o - out) / 3;
    // 3. the stops: their voxels ask as well; outside the sorted part one per cell of the cloud's own frame, as before
    cells_.Clear();
    const float* p = stops;
    for (size_t i = 0; i < n_stops; ++i, p += 3) {
      const double w[3] = {R[0] * p[0] + R[1] * p[1] + R[2] * p[2] + t[0], R[3] * p[0] + R[4] * p[1] + R[5] * p[2] + t[1], R[6] * p[0] + R[7] * p[1] + R[8] * p[2] + t[2]};
      const long v = Voxel(w, inv);
      where_[total + i] = static_cast<int32_t>(v);
      if (v >= 0) {
        state_[v] |= 1;
        continue;
      }
      ++st.outside;
      if (cells_.Taken(p, inv)) continue;
      o[0] = p[0];
      o[1] = p[1];
      o[2] = p[2];
      o += 3;
    }
    // 4. one point at the centre of every voxel that asked and has not enough readings of its own (in the order in which the points came, so that the same input gives the same cloud)
    const auto single = [&](long v) {
      if (v < 0 || count_[v] >= opt.min_points || state_[v] != 1) return;
      state_[v] = 3;
      const long ix = v % nx_, iy = (v / nx_) % nx_, iz = v / (static_cast<long>(nx_) * nx_);
      const double c[3] = {(base_[0] + ix + 0.5) * opt.voxel - t[0], (base_[1] + iy + 0.5) * opt.voxel - t[1], (base_[2] + iz + 0.5) * opt.voxel - t[2]};
      o[0] = static_cast<float>(R[0] * c[0] + R[3] * c[1] + R[6] * c[2]);   // back into the cloud's frame: R^T (c - t)
      o[1] = static_cast<float>(R[1] * c[0] + R[4] * c[1] + R[7] * c[2]);
      o[2] = static_cast<float>(R[2] * c[0] + R[5] * c[1] + R[8] * c[2]);
      o += 3;
      ++st.single;
    };
    for (size_t i = 0; i < total; ++i) {
      const int32_t v = where_[i];
      single(v < -1 ? -static_cast<long>(v) - 2 : v);
    }
    for (size_t i = 0; i < n_stops; ++i) single(where_[total + i]);
    if (stats) *stats = st;
    return static_cast<size_t>(o - out) / 3;
  }

  static constexpr size_t kMostZones = 16;
  static constexpr size_t kMostCells = 16000000;   // voxels of the sorted part at most (the fleet's map: 0.54 million)
  static size_t CellCount(const MapCloudOptions& o) {
    const double inv = 1.0 / o.voxel;
    const size_t nx = 2 * static_cast<size_t>(std::ceil(o.half_xy * inv)) + 1, nz = 2 * static_cast<size_t>(std::ceil(o.half_z * inv)) + 1;
    return nx * nx * nz;
  }
  // The sorted part must not have more voxels than kMostCells: half_xy and half_z are made smaller together until it fits. true: they were
  static bool Fit(MapCloudOptions* o) {
    bool cut = false;
    for (int i = 0; i < 100 && CellCount(*o) > kMostCells; ++i) {
      o->half_xy *= 0.95;
      o->half_z *= 0.95;
      cut = true;
    }
    return cut;
  }

 private:
  // the voxel of a point of the map's frame inside the sorted part, -1 outside
  long Voxel(const double* w, double inv) const {
    if (!usable_ || !Near(w)) return -1;                                        // (no number, or too far for a whole number: outside)
    const long ix = static_cast<long>(std::floor(w[0] * inv)) - base_[0], iy = static_cast<long>(std::floor(w[1] * inv)) - base_[1], iz = static_cast<long>(std::floor(w[2] * inv)) - base_[2];
    if (ix < 0 || iy < 0 || iz < 0 || ix >= nx_ || iy >= nx_ || iz >= nz_) return -1;
    return ix + nx_ * (iy + static_cast<long>(nx_) * iz);
  }
  // three numbers, none farther than 10,000 km from the origin (false for what is no number)
  static bool Near(const double* w) { return std::fabs(w[0]) < 1e7 && std::fabs(w[1]) < 1e7 && std::fabs(w[2]) < 1e7; }
  // cells of the cloud's own frame that already have a stop (outside the sorted part): a small table with open addressing
  struct Cells {
    static constexpr size_t kSize = 1 << 14;
    std::vector<uint64_t> key = std::vector<uint64_t>(kSize, 0);
    size_t used = 0;
    void Clear() {
      if (used) std::fill(key.begin(), key.end(), 0);
      used = 0;
    }
    bool Taken(const float* p, double inv) {
      if (!(std::fabs(p[0]) < 1e5f && std::fabs(p[1]) < 1e5f && std::fabs(p[2]) < 1e5f)) return false;   // (no number, or beyond every cell: the point stays)
      const int64_t a = static_cast<int64_t>(std::floor(p[0] * inv)) + 4096, b = static_cast<int64_t>(std::floor(p[1] * inv)) + 4096, c = static_cast<int64_t>(std::floor(p[2] * inv)) + 4096;
      const uint64_t k = (static_cast<uint64_t>(a) << 42 | static_cast<uint64_t>(b & 0x1fffff) << 21 | static_cast<uint64_t>(c & 0x1fffff)) + 1;   // never 0
      if (used * 2 >= kSize) return false;                                    // (full: the rest stays, a point too many does no harm out there)
      size_t h = static_cast<size_t>(k * 0x9E3779B97F4A7C15ull >> 50) & (kSize - 1);
      while (key[h] != 0) {
        if (key[h] == k) return true;
        h = (h + 1) & (kSize - 1);
      }
      key[h] = k;
      ++used;
      return false;
    }
  };

  int nx_ = 0, nz_ = 0;
  bool usable_ = true;                   // the pose of this cloud can be used
  long base_[3] = {0, 0, 0};
  std::vector<uint8_t> count_, state_;   // per voxel: readings that may mark (saturating); 1 = wants its one point, 3 = has it
  std::vector<int32_t> where_;
  std::vector<uint8_t> edge_;            // per reading: next to a face of its voxel
  Cells cells_;
};

}  // namespace depth_estimation
