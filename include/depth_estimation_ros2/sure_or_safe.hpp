// The points of a window for networks that give every value of a pixel a PROBABILITY (two values per cell; direct_stages.h, ds_head2 with safe > 0).
//
// The network says itself where the map's ray may end: its SAFE VALUE, up to which the ray is free with a probability of 90 % (learned on exact distances, for every kind of place). The trust of a pixel
// is either 0.7 or more: a SURE reading (trusted, and its safe value is not nearer than 4/5 of its distance), or 0.345 x (c + disparity of the reading / disparity of its safe value); c = 1 for a FAIR reading
// (F7Pipeline::Options::fair_trust), else 0:
//   POINT (marks an obstacle)          a sure reading; a fair one nearer than near_range that `support` of its 24 neighbours confirm within 10 %
//   STOP  (thinned, only ends the ray) the safe value of every uncertain pixel, or the nearest continuation of the trusted surfaces around it (own_or_fill.hpp) where that is nearer,
//                                      unless its own point stands there already
//                                      A STOP NEEDS COMPANY: it stands no nearer than the `company`-th nearest end among the 24 pixels around it. A real thing is seen by more than one pixel, and a
//                                      single stop close to the drone fills a voxel that the rays of hundreds of other pixels have to pass
// A pixel without a reading of its own (the camera's half of a pair that the other camera does not see) stops at the nearest value within `hole` pixels.
#ifndef DEPTH_ESTIMATION_ROS2_SURE_OR_SAFE_HPP_
#define DEPTH_ESTIMATION_ROS2_SURE_OR_SAFE_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "depth_estimation_ros2/own_or_fill.hpp"

namespace depth_estimation {

struct SureRule {
  float near_range = 4.f;   // [m] uncertain readings nearer than this mark an obstacle if their neighbours confirm them
  int support = 16;         // so many of the 24 neighbours (two thirds; 6 until 2026-12-24: uncertain readings around a bright lamp confirmed each other and filled a voxel in the air)
  int hole = 8;             // [window pixels] how far a pixel without a reading of its own looks for the nearest value
  int around = 8;           // [window pixels] how far an uncertain pixel looks for trusted surfaces; 0 = its safe value alone
  int company = 10;         // of the 24 neighbours so many must end their rays as near as a stop (within 10 %), else it moves back to them; 0 = every stop stays where it is
};
constexpr float kSure = 0.7f, kSafeStep = 0.345f, kSafeFair = 0.346f;   // as in direct_stages.cu
constexpr float kSafeShare = 0.1f, kFairTrust = 0.5f;                    // F7Pipeline::Options::safe_share (the node's parameter safe_share) and fair_trust: the probability that something stands in front of a safe value; the trust of a fair reading
constexpr float kSafeShares[3] = {0.05f, 0.1f, 0.25f};                   // the network has learned the safe values for these (kLevels in direct_stages.cu)
// disparity of an uncertain pixel's reading / that of its safe value, out of its trust (st: its state)
inline float SafeRatio(uint8_t st, float t) { return st == 2 ? 1.f : std::min(std::max((t > kSafeFair ? t - kSafeStep : t) / kSafeStep, 0.02f), 1.f); }

namespace sure_detail {
// o[i] = the larger of a[i] and b[i]
inline void Larger(const float* a, const float* b, float* o, int n) { for (int i = 0; i < n; ++i) o[i] = a[i] > b[i] ? a[i] : b[i]; }
// The largest value within R <= 8 pixels to all sides, by doubling: maxima of 2, 4, 8, .. neighbours, then two of them that overlap. in: [H, W]; work: 2 H W floats; the result replaces in
inline void SlidingMax(float* in, int H, int W, int R, float* work) {
  const int L = 2 * R + 1;
  int s = 1;
  while (2 * s <= L) s *= 2;
  std::vector<float> line(static_cast<size_t>(W) + 4 * R + 2 * s, 0.f);          // (zeros on both sides)
  for (int r = 0; r < H; ++r) {
    float *a = in + static_cast<size_t>(r) * W, *l = line.data();
    std::fill(line.begin(), line.end(), 0.f);
    std::copy(a, a + W, l + R);
    const int n = W + 2 * R + s;                                                 // l[i] = the largest of i .. i + k - 1 after the step for k
    for (int k = 1; k < s; k *= 2) for (int i = 0; i < n; ++i) l[i] = l[i] > l[i + k] ? l[i] : l[i + k];
    Larger(l, l + L - s, a, W);
  }
  // the same down the columns, whole rows at a time
  const size_t w = static_cast<size_t>(W);
  float* t = work;                                                              // [H + 2 R + s, W]: R rows of zeros above, the rest below
  std::fill_n(t, R * w, 0.f);
  std::copy(in, in + H * w, t + R * w);
  std::fill_n(t + (R + H) * w, (R + s) * w, 0.f);
  for (int k = 1; k < s; k *= 2) for (int i = 0; i + k < H + 2 * R + s; ++i) Larger(t + i * w, t + (i + k) * w, t + i * w, W);
  for (int r = 0; r < H; ++r) Larger(t + r * w, t + (r + L - s) * w, in + r * w, W);
}
// STOPS WITHOUT COMPANY move away: stop[i] = at most 1.1 x the company-th largest of max(point, stop) among the 24 neighbours (all taken before any stop moves); nothing of it is left where the
// pixel's own point (or the upper range limit) stands. A stop with nothing around it to go back to stays where it is: something thin in front of the open sky.   ends: [H + 4, line] with line >= W + 4, scratch
inline void Company(int H, int W, int company, float qlo, const float* point, float* stop, uint8_t* use, float* ends, size_t line) {
  constexpr int E = 2;
  std::fill_n(ends, (H + 2 * E) * line, 0.f);
  for (int r = 0; r < H; ++r) Larger(point + static_cast<size_t>(r) * W, stop + static_cast<size_t>(r) * W, ends + (r + E) * line + E, W);
  for (int r = 0; r < H; ++r) {
    float* s = stop + static_cast<size_t>(r) * W;
    const float *v = point + static_cast<size_t>(r) * W, *mid = ends + (r + E) * line + E;
    uint8_t* u = use + static_cast<size_t>(r) * W;
    for (int c = 0; c < W; ++c) {
      if (!(s[c] > 0.f)) continue;
      float e[24];
      int n = 0;
      for (int dy = -E; dy <= E; ++dy) {
        const float* b = mid + dy * static_cast<ptrdiff_t>(line) + c - E;
        for (int i = 0; i < 2 * E + 1; ++i) if (dy != 0 || i != E) e[n++] = 1.1f * b[i];
      }
      int near = 0;
      for (int i = 0; i < 24; ++i) near += e[i] >= s[c];
      if (near >= company) continue;
      std::nth_element(e, e + company - 1, e + 24, [](float a, float b) { return a > b; });
      if (!(e[company - 1] > 0.f)) continue;
      s[c] = e[company - 1] > std::max(1.02f * v[c], qlo) ? e[company - 1] : 0.f;
      if (s[c] == 0.f && u[c] == 2) u[c] = 0;
    }
  }
}
}  // namespace sure_detail

// q = kq / range, state (0 none, 1 measured, 2 filled from a neighbour), trust: one window [H, W].   qlo, qhi: the range limits (a reading nearer than the lower one stands at it)
// scratch: two vectors.   point, stop: q of the pixel's point and of its stop, 0 = none.   use: 0 nothing, 1 trusted reading, 2 only a stop, 4 uncertain reading that marks
inline void SureOrSafe(int H, int W, float kq, const float* q, const uint8_t* st, const float* tr, const SureRule& p, float qlo, float qhi, std::vector<float>* scratch, float* point, float* stop, uint8_t* use,
                       std::vector<float>* fill, std::vector<uint8_t>* from) {
  constexpr int G = 8, E = 2;                                                   // pixels treated together; border of the readings
  const float qn = p.near_range > 0.f ? kq / p.near_range : INFINITY;
  const size_t line = static_cast<size_t>(W) + 2 * E + G, n = static_cast<size_t>(H) * W;
  scratch->resize((H + 2 * E) * line + n + static_cast<size_t>(H + 6 * std::max(0, p.hole) + 2) * W);
  float* const own = scratch->data() + E * line + E;                            // the readings inside the range limits; no reading and the border: a number that agrees with none
  std::fill_n(scratch->data(), (H + 2 * E) * line, -1e9f);
  bool holes = false;
  for (int r = 0; r < H; ++r) {
    const size_t row = static_cast<size_t>(r) * W;
    const float *a = q + row, *t = tr + row;
    const uint8_t* g = st + row;
    float *o = own + r * line, *v = point + row, *s = stop + row;
    uint8_t* u = use + row;
    for (int c = 0; c < W; ++c) o[c] = a[c] > 0.f && g[c] != 0 ? std::min(a[c], qhi) : -1e9f;      // (a number that is none fails every comparison)
    for (int c0 = 0; c0 < W; c0 += G) {
      const int m = std::min(G, W - c0);
      int plain = 1;
      for (int i = 0; i < m; ++i) plain &= (o[c0 + i] >= qlo) & (t[c0 + i] >= kSure);
      if (plain) {                                                              // trusted readings only
        for (int i = 0; i < m; ++i) { v[c0 + i] = o[c0 + i]; s[c0 + i] = 0.f; u[c0 + i] = 1; }
        continue;
      }
      for (int c = c0; c < c0 + m; ++c) {
        v[c] = s[c] = 0.f;
        u[c] = 0;
        if (!(o[c] > 0.f)) continue;
        if (t[c] >= kSure) { if (o[c] >= qlo) { v[c] = o[c]; u[c] = 1; } else u[c] = 9; continue; }   // 9: trusted, farther than the upper range limit
        if (g[c] == 1 && !(t[c] > 1e-4f)) { u[c] = 8; holes = true; continue; }                     // 8: no reading of its own
        const float x = std::min(a[c] / SafeRatio(g[c], t[c]), qhi);
        s[c] = x >= qlo ? x : 0.f;
      }
    }
  }
  if (holes && p.hole > 0) {
    float* const near = scratch->data() + (H + 2 * E) * line;
    sure_detail::Larger(point, stop, near, static_cast<int>(n));
    sure_detail::SlidingMax(near, H, W, p.hole, near + n);
    for (size_t i = 0; i < n; ++i) if (use[i] == 8) stop[i] = near[i];
  }
  if (p.around > 0) {                                                           // the released fill: continuations of the trusted readings, every other pixel asks for one
    OwnRule a;
    for (int j = 0; j < 4; ++j) a.apart[j] = a.agree_near[j] = a.agree_far[j] = kSure;
    a.surface = a.base = a.solid = kSure;
    a.near_range = 0.f;
    a.radius = static_cast<float>(p.around);
    fill->resize(n + 1);
    from->resize(n);
    std::vector<float>* const work = scratch + 1;
    OwnOrFill(H, W, kq, q, st, tr, a, qlo, qhi, work, fill->data(), from->data(), nullptr);
    for (size_t i = 0; i < n; ++i) if (((*from)[i] == 2 || (*from)[i] == 3) && (*fill)[i] > stop[i] && use[i] != 1 && use[i] != 9) stop[i] = (*fill)[i];
  }
  for (int r = 0; r < H; ++r) {
    const size_t row = static_cast<size_t>(r) * W;
    const float *o = own + r * line, *t = tr + row;
    float *v = point + row, *s = stop + row;
    uint8_t* u = use + row;
    for (int c0 = 0; c0 < W; c0 += G) {
      const int m = std::min(G, W - c0);
      int ask = 0, open = 0;
      for (int i = 0; i < m; ++i) { open |= u[c0 + i] != 1; ask |= (u[c0 + i] == 0) & (o[c0 + i] > qn) & (t[c0 + i] > kSafeFair); }
      if (!open) continue;
      if (ask) {                                                                // how many of the 24 neighbours say the same
        float x[G], tol[G];
        int32_t agree[G] = {0};
        for (int i = 0; i < G; ++i) { x[i] = o[c0 + i]; tol[i] = 0.1f * std::fabs(x[i]); }
        for (int dy = -E; dy <= E; ++dy)
          for (int dx = -E; dx <= E; ++dx) {
            if (dy == 0 && dx == 0) continue;
            const float* b = o + dy * static_cast<ptrdiff_t>(line) + c0 + dx;
            for (int i = 0; i < G; ++i) agree[i] += std::fabs(b[i] - x[i]) <= tol[i];
          }
        for (int i = 0; i < m; ++i)
          if (u[c0 + i] == 0 && t[c0 + i] > kSafeFair && x[i] > qn && x[i] >= qlo && agree[i] >= p.support) { v[c0 + i] = x[i]; u[c0 + i] = 4; }
      }
      for (int c = c0; c < c0 + m; ++c) {
        if (u[c] == 1) continue;
        if (u[c] >= 8) u[c] = 0;
        if (!(s[c] > 1.02f * v[c])) s[c] = 0.f;                                 // (the pixel's own point ends the ray there)
        if (u[c] == 0 && s[c] > 0.f) u[c] = 2;
      }
    }
  }
  if (p.company > 0) sure_detail::Company(H, W, std::min(p.company, 24), qlo, point, stop, use, scratch->data(), line);
}

}  // namespace depth_estimation
#endif  // DEPTH_ESTIMATION_ROS2_SURE_OR_SAFE_HPP_
