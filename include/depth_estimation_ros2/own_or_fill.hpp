// The point of a window pixel: its own reading, or the value of the trusted surfaces around it (part of the safe cloud).
//
// One trust limit for every pixel is wrong in two places.  BESIDE A NEARER SURFACE a reading of the far background is often a look through the edge of that surface even
// at trust 0.8 - 0.9 (LiDAR, 1.6 - 2.5 x nearer surface within 2 pixels: every second one).  5 - 8 PIXELS AWAY FROM IT the safe value is a false point in 50 - 96 % of the
// cases, while the pixel's own reading of the background is right or harmless, even with little trust, when the background around it says the same.
//
// For every pixel that is not trusted beyond doubt the 8 window directions are searched for the first trusted pixel (at most `radius` steps); each one is continued linearly
// back to the pixel with its slope to the trusted pixel 3 steps behind it, kept within +-15 % of it.  Known then: the nearest continuation `best` (the safe value), how many of
// the continuations AGREE with the pixel's own reading (within `tol`), and the number of steps `way` to the first trusted pixel that is more than `nearer` times nearer.
#ifndef DEPTH_ESTIMATION_ROS2_OWN_OR_FILL_HPP_
#define DEPTH_ESTIMATION_ROS2_OWN_OR_FILL_HPP_

#include <opencv2/core/hal/intrin.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace depth_estimation {

struct OwnRule {
  float surface = 0.7f;                               // trust from which a reading counts as a surface for its neighbours (trust_min)
  float base = 0.7f;                                  // trust limit where no nearer surface is around (trust_min)
  float apart[4] = {0.95f, 0.95f, 0.70f, 0.45f};      // fewer than `need` continuations agree with the own reading: limits with the nearer surface 1, 2, 3 - 4, 5 - 8 steps away
  float agree_near[4] = {0.95f, 0.95f, 0.80f, 0.f};   // `need` or more agree, own reading inside near_range
  float agree_far[4] = {0.95f, 0.95f, 0.50f, 0.f};    // `need` or more agree, own reading beyond near_range
  // A pixel that gets no point clears its direction in the map, so a direction with an uncertain NEAR reading gets that reading instead of nothing:
  float near_range = 4.f;                             // [m] (0: off)
  float near_trust = 0.10f;                           // no safe value: the own reading inside near_range from this trust on
  float near_trust_filled = 0.10f;                    // a safe value more than 5 % farther than the own reading inside near_range: the own reading from this trust on, if near_support of its 24 neighbours agree within 10 %
  float far_trust = 0.50f;                            // no safe value: the own reading beyond near_range from this trust on
  // Safe values that rest on little (use 3 instead of 2): fewer than weak_dirs of the 8 continuations lie within 10 % of the value, or the trusted reading it comes from is
  // more than weak_beside metres beside the pixel's direction. The map gets such a point thinned if the user wants it (CloudOptions::sparse_weak).
  float weak_dirs = 2.f, weak_beside = 0.10f;         // [m]
  bool clamp = true;                                  // a trusted reading nearer than the lower range limit is a surface at that limit, not an empty direction (own hull and rotors are taken out by the body mask)
  bool clamp_near = true;                             // the same for an uncertain reading (from near_trust on): use 4 and 5, only as a thinned point (CloudBuilder::Append)
  bool straight = true;                               // a continuation comes NEARER than the trusted pixel it starts from only on a surface that is straight for 6 steps. On a body of a few pixels
                                                      // the slope is noise: points up to 15 % in front of it (another drone in flight: a false obstacle in front of it in 40 % of the moments, with this 2 %)
  float guard_gap = 0.1f;                             // [m] an own reading that only a lowered limit accepts (trust below `base`) keeps a point that ends the map's ray at the nearer continuation, if that lies
                                                      // at least this far in front of it (a large number: off)
  float near_support = 6.f, slack = 1.05f, tol = 0.15f, need = 2.f, nearer = 1.15f, radius = 8.f, solid = 0.95f;   // solid: the largest limit of all
};

// What the pixels c .. c + 3 see along the 8 window directions; cont 0 and first R + 1: no trusted pixel within R steps
struct OwnLook {
  float cont[8][4];                                   // the continuation
  int32_t first[8][4];                                // steps to the first trusted pixel
  float best[4];                                      // the largest continuation
  float ahead[4];                                     // the same without the straight condition
  int32_t from[4], agree[4];                          // its steps; how many continuations agree with the own reading
};

// here: the surface values at pixel c (0: no surface; a border of R + 6 zeros around the window), line: their row length; o: the own readings
inline void LookAround(const float* here, ptrdiff_t line, int R, const float* o, float tol, bool straight, OwnLook* l) {
  static const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1}, DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
#if CV_SIMD128
  const cv::v_float32x4 zero = cv::v_setzero_f32(), three = cv::v_setall_f32(3.f), low = cv::v_setall_f32(0.85f), high = cv::v_setall_f32(1.15f), own = cv::v_load(o), near = cv::v_setall_f32(tol) * own, bend = cv::v_setall_f32(0.3f), flat = cv::v_setall_f32(0.01f);
  cv::v_float32x4 best = zero, ahead = zero;
  cv::v_int32x4 from = cv::v_setzero_s32(), agree = cv::v_setzero_s32();
  for (int d = 0; d < 8; ++d) {
    const ptrdiff_t step = DY[d] * line + DX[d];
    cv::v_float32x4 d1 = zero, d2 = zero, d3 = zero;
    cv::v_int32x4 k = cv::v_setall_s32(R + 1);
    const float* s = here + step;
    for (int j = 1; j <= R; ++j, s += step) {
      const cv::v_float32x4 v = cv::v_load(s), hit = (v > zero) & (d1 == zero);
      if (!cv::v_check_any(hit)) continue;
      d1 = cv::v_select(hit, v, d1);
      d2 = cv::v_select(hit, cv::v_load(s + 3 * step), d2);
      d3 = cv::v_select(hit, cv::v_load(s + 6 * step), d3);
      k = cv::v_select(cv::v_reinterpret_as_s32(hit), cv::v_setall_s32(j), k);
      if (cv::v_check_all(d1 > zero)) break;
    }
    d2 = cv::v_select(d2 > zero, d2, d1);
    const cv::v_float32x4 slope = (d2 - d1) / three;                           // the line through it and the pixel 3 steps behind it, fused where the compiler fuses it as well
    cv::v_float32x4 v = cv::v_min(cv::v_max(cv::v_fma(zero - slope, cv::v_cvt_f32(k), d1), low * d1), high * d1);
    ahead = cv::v_max(ahead, v);
    if (straight) {
      const cv::v_float32x4 step1 = d1 - d2, line6 = (d3 > zero) & (cv::v_abs(step1 - (d2 - d3)) <= cv::v_max(bend * cv::v_abs(step1), flat * d1));
      v = cv::v_select(v > d1, cv::v_select(line6, v, d1), v);
    }
    const cv::v_float32x4 more = v > best;
    best = cv::v_select(more, v, best);
    from = cv::v_select(cv::v_reinterpret_as_s32(more), k, from);
    agree = agree - cv::v_reinterpret_as_s32((v > zero) & (cv::v_abs(v - own) <= near));
    cv::v_store(l->cont[d], v);
    cv::v_store(l->first[d], k);
  }
  cv::v_store(l->best, best);
  cv::v_store(l->ahead, ahead);
  cv::v_store(l->from, from);
  cv::v_store(l->agree, agree);
#else
  for (int i = 0; i < 4; ++i) {
    l->best[i] = l->ahead[i] = 0.f;
    l->from[i] = l->agree[i] = 0;
    for (int d = 0; d < 8; ++d) {
      const ptrdiff_t step = DY[d] * line + DX[d];
      const float* s = here + i + step;
      int k = 1;
      while (k <= R && !(*s > 0.f)) { ++k; s += step; }
      l->first[d][i] = k;
      l->cont[d][i] = 0.f;
      if (k > R) continue;
      const float d1 = *s, d2 = s[3 * step] > 0.f ? s[3 * step] : d1;
      float v = std::min(std::max(d1 - (d2 - d1) / 3.f * k, 0.85f * d1), 1.15f * d1);
      l->ahead[i] = std::max(l->ahead[i], v);
      if (straight && v > d1) {
        const float d3 = s[6 * step];
        if (!(d3 > 0.f && std::fabs((d1 - d2) - (d2 - d3)) <= std::max(0.3f * std::fabs(d1 - d2), 0.01f * d1))) v = d1;
      }
      if (v > l->best[i]) { l->best[i] = v; l->from[i] = k; }
      l->cont[d][i] = v;
      l->agree[i] += std::fabs(v - o[i]) <= tol * o[i];
    }
  }
#endif
}

// q = kq / range, state (0 none, 1 measured, 2 filled), trust: one window [H, W], W a multiple of 4.   scratch: kept by the caller from set to set
// value: q of the point, 0 = none.   use: 0 nothing, 1 own reading, 2 safe value, 3 safe value that rests on little, 4 uncertain own reading where nothing else gives a point,
// 5 safe value with an uncertain own reading IN FRONT of it (value: the safe value, the own reading is q), 6 own reading outside the range limits (no point),
// 7 safe value in place of a reading that would be trusted if no nearer surface were beside it, or that lies beyond the upper range limit
// front (optional): beside a safe value (use 2, 3, 7) that the straight condition keeps more than 2 % behind the nearest continuation: that continuation, 0 = none. On a slanted surface that is not
// straight enough the safe value stands BEHIND it; a point in front of it that marks nothing keeps the map from clearing the surface. The same in front of an own reading that only a lowered limit accepts (guard_gap): with both the
// map's ray ends no more than 0.1 m farther away than with one trust limit for every pixel (measured inside 4 m: at most one in 5,000 does; farther out 2 % of the distance are allowed)
inline void OwnOrFill(int H, int W, float kq, const float* q, const uint8_t* st, const float* tr, const OwnRule& p, float qlo, float qhi, std::vector<float>* scratch, float* value, uint8_t* use, float* front = nullptr) {
  static const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1}, DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
  const int R = static_cast<int>(p.radius), E = R + 6, B = 8, BW = (W + B - 1) / B, BH = (H + B - 1) / B;
  const ptrdiff_t L = W + 2 * E;
  const float qn = p.near_range > 0.f ? kq / p.near_range : 1e30f;                   // a larger q is a nearer surface
  const float top = p.clamp ? qhi : INFINITY;
  const float least = p.clamp_near && p.near_range > 0.f ? std::min(p.surface, p.near_trust) : p.surface;   // from this trust on a reading nearer than the lower range limit is one at that limit
  // The readings that count as a surface, with a border of zeros (no step of a search has to ask whether it is still inside the window), and the largest one of the blocks around
  // every pixel (they hold everything within 8 steps): a quick way out for smooth regions and for those without any surface
  const size_t inner = static_cast<size_t>(H + 2 * E) * L;
  scratch->resize(inner + static_cast<size_t>(BH) * BW + 3 * W);
  float *const surf = scratch->data() + E * L + E, *const most = scratch->data() + inner, *const column = most + static_cast<size_t>(BH) * BW, *const around = column + W, *const o = around + W;
  std::fill_n(scratch->data(), E * L, 0.f);
  std::fill_n(surf + H * L - E, E * L, 0.f);
  for (int r = 0; r < H; ++r) {
    const float *a = q + static_cast<size_t>(r) * W, *t = tr + static_cast<size_t>(r) * W;
    const uint8_t* g = st + static_cast<size_t>(r) * W;
    float* s = surf + r * L;
    std::fill_n(s - E, E, 0.f);
    std::fill_n(s + W, E, 0.f);
    if (r % B == 0) std::fill_n(column, W, 0.f);
    int c = 0;
#if CV_SIMD128
    for (const cv::v_float32x4 v_top = cv::v_setall_f32(top), v_surface = cv::v_setall_f32(p.surface), v_lo = cv::v_setall_f32(qlo), v_hi = cv::v_setall_f32(qhi); c < W; c += 4) {
      const cv::v_float32x4 v = cv::v_load(a + c), x = cv::v_select(v > v_top, v_top, v);
      const cv::v_float32x4 own = cv::v_reinterpret_as_f32(cv::v_reinterpret_as_s32(cv::v_load_expand_q(g + c)) == cv::v_setall_s32(1));
      const cv::v_float32x4 y = x & own & (cv::v_load(t + c) >= v_surface) & (x >= v_lo) & (x <= v_hi);
      cv::v_store(s + c, y);
      cv::v_store(column + c, cv::v_max(cv::v_load(column + c), y));
    }
#endif
    for (; c < W; ++c) {
      const float x = a[c] > top ? top : a[c];
      s[c] = g[c] == 1 && t[c] >= p.surface && x >= qlo && x <= qhi ? x : 0.f;
      column[c] = std::max(column[c], s[c]);
    }
    if (r % B == B - 1 || r == H - 1)
      for (int b = 0; b < BW; ++b) most[static_cast<size_t>(r / B) * BW + b] = *std::max_element(column + b * B, column + std::min(W, (b + 1) * B));
  }
  if (front) std::fill_n(front, static_cast<size_t>(H) * W, 0.f);
  OwnLook look;
  for (int r = 0; r < H; ++r) {
    const float *a = q + static_cast<size_t>(r) * W, *t = tr + static_cast<size_t>(r) * W;
    const uint8_t* g = st + static_cast<size_t>(r) * W;
    float* v = value + static_cast<size_t>(r) * W;
    uint8_t* u = use + static_cast<size_t>(r) * W;
    if (r % B == 0)
      for (int b = 0; b < BW; ++b) {
        float m = 0.f;
        for (int y = std::max(0, r / B - 1); y <= std::min(BH - 1, r / B + 1); ++y)
          for (int x = std::max(0, b - 1); x <= std::min(BW - 1, b + 1); ++x) m = std::max(m, most[static_cast<size_t>(y) * BW + x]);
        std::fill_n(around + b * B, std::min(B, W - b * B), R <= B ? m : INFINITY);
      }
    // The own readings that are trusted beyond doubt, or trusted with nothing nearer around. (Comparisons with a trust that is not a number are false: no trust.)
    int32_t sure[4];
    for (int c0 = 0; c0 < W; c0 += 4) {
#if CV_SIMD128
      const cv::v_float32x4 x = cv::v_load(a + c0), tt = cv::v_load(t + c0);
      const cv::v_int32x4 s = cv::v_reinterpret_as_s32(cv::v_load_expand_q(g + c0));
      const cv::v_float32x4 own = cv::v_reinterpret_as_f32(s == cv::v_setall_s32(1)), oo = cv::v_select((x > cv::v_setall_f32(top)) & (tt >= cv::v_setall_f32(least)) & own, cv::v_setall_f32(top), x);
      const cv::v_float32x4 yes = own & (x > cv::v_setzero_f32()) & ((tt >= cv::v_setall_f32(p.solid)) | ((tt >= cv::v_setall_f32(p.base)) & (cv::v_load(around + c0) <= cv::v_setall_f32(p.nearer) * oo)));
      const cv::v_float32x4 in = (oo >= cv::v_setall_f32(qlo)) & (oo <= cv::v_setall_f32(qhi));
      cv::v_store(v + c0, oo & yes & in);
      if (cv::v_check_all(yes & in)) { std::memset(u + c0, 1, 4); continue; }
      cv::v_store(o, oo);
      cv::v_store(sure, cv::v_reinterpret_as_s32(yes));
#else
      for (int i = 0; i < 4; ++i) {
        const int c = c0 + i;
        o[i] = g[c] == 1 && a[c] > top && t[c] >= least ? top : a[c];
        sure[i] = g[c] == 1 && a[c] > 0.f && (t[c] >= p.solid || (t[c] >= p.base && around[c] <= p.nearer * o[i]));
        v[c] = sure[i] && o[i] >= qlo && o[i] <= qhi ? o[i] : 0.f;
      }
#endif
      bool looked = false;
      for (int i = 0; i < 4; ++i) {
        const int c = c0 + i;
        u[c] = 0;
        const float m = o[i];
        auto own_reading = [&]() { const bool in = m >= qlo && m <= qhi; u[c] = in ? 1 : 6; v[c] = in ? m : 0.f; };
        if (sure[i]) { own_reading(); continue; }
        if (g[c] == 0 || !(a[c] >= 0.f)) continue;                              // (q = 0, infinitely far: a reading like every other far one)
        const bool any = around[c] > 0.f;                                      // (a surface somewhere around)
        if (any && !looked) { LookAround(surf + r * L + c0, L, R, o, p.tol, p.straight, &look); looked = true; }
        const float cont = !any ? 0.f : p.clamp ? std::min(look.best[i], qhi) : look.best[i];   // a continuation nearer than the lower range limit: a surface at that limit, like a trusted reading
        const float best = cont >= qlo && cont <= qhi ? cont : 0.f;
        if (g[c] == 1) {
          const bool near = m > qn;
          float lim = p.base;
          if (best > 1.1f * m) {
            const float qx = p.nearer * m, *here = surf + r * L + c;
            int way = R + 1;                                                   // (none within the radius)
            for (int d = 0; d < 8; ++d)
              for (int s1 = look.first[d][i]; s1 < way && s1 <= R; ++s1)
                if (here[s1 * (DY[d] * L + DX[d])] > qx) { way = s1; break; }
            if (way <= R) {
              const int k = way <= 2 ? way - 1 : way <= 4 ? 2 : 3;
              lim = static_cast<float>(look.agree[i]) < p.need ? p.apart[k] : near ? p.agree_near[k] : p.agree_far[k];
            }
          }
          if (t[c] >= lim) {
            own_reading();
            // Accepted by a lowered limit only: the map's ray must not end farther away than at the nearer safe value. That stays as a point in front (front), or takes the
            // place of an own reading beyond the upper range limit, which gives no point
            if (!(t[c] >= p.base) && best > 1.02f * m) {
              const float ahead = std::min(look.ahead[i], qhi);
              const bool out = m < qlo;
              if (out) { u[c] = 7; v[c] = best; }
              if (front && (out ? look.ahead[i] > 1.02f * best : kq / m - kq / ahead >= p.guard_gap)) front[static_cast<size_t>(r) * W + c] = ahead;
            }
            continue;
          }
          if (!(best > 0.f)) {
            if (m <= qhi && ((near && t[c] >= p.near_trust) || (!near && p.near_range > 0.f && t[c] >= p.far_trust))) { u[c] = 4; v[c] = m >= qlo ? m : 0.f; }
            continue;
          }
          if (near && t[c] >= p.near_trust_filled && m <= qhi && m > p.slack * best) {
            int n = 0;
            for (int rr = std::max(0, r - 2); rr <= std::min(H - 1, r + 2); ++rr)
              for (int cc = std::max(0, c - 2); cc <= std::min(W - 1, c + 2); ++cc) {
                const size_t j = static_cast<size_t>(rr) * W + cc;
                n += (rr != r || cc != c) && st[j] == 1 && std::fabs((p.clamp_near ? std::min(q[j], qhi) : q[j]) - m) <= 0.1f * m;
              }
            if (static_cast<float>(n) >= p.near_support) { u[c] = 5; v[c] = best; continue; }
          }
        }
        if (best > 0.f) {
          int dirs = 0;
          for (int d = 0; d < 8; ++d) dirs += look.cont[d][i] >= 0.9f * best;
          const float beside = static_cast<float>(look.from[i]) * kq / best / 126.05f;         // steps x range / pixels per radian (2.2 per degree)
          u[c] = g[c] == 1 && t[c] >= p.base ? 7 : static_cast<float>(dirs) < p.weak_dirs || beside > p.weak_beside ? 3 : 2;
          v[c] = best;
          if (front && look.ahead[i] > 1.02f * best) front[static_cast<size_t>(r) * W + c] = std::min(look.ahead[i], qhi);
        }
      }
    }
  }
}

}  // namespace depth_estimation
#endif  // DEPTH_ESTIMATION_ROS2_OWN_OR_FILL_HPP_
