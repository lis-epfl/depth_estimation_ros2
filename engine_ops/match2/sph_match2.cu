// SphMatch2, see sph_match2.h. One thread block = one image row (W left positions x W right positions), one warp = 16 positions.
//   phase 1   every thread one position (left or right): 64 channels, layer norm, FP16 features to shared memory
//   phase 2   warp = tile COLUMN J0 (16 right positions): scores of the tiles on, below and next to the diagonal on the tensor cores (FP32 sums),
//             stored row by row for the lookups; column maximum; kernel K = exp(score - maximum), kept in REGISTERS only
//   passes    column part: column sums over K -> b, then this column's share of every row sum -> shared memory (8 bytes per thread and tile);
//             row part (warp = tile ROW I0 = NT - 1 - J0: long rows with short columns): adds the shares -> a
//   read-out  the last column part also leaves the largest product of every column PAIR; the row part finds the best match k1, the best one
//             outside k1 +- 2 (k2) and a; one more column part with the final a: best left partner of every column (left-right check)
//   outputs   2 threads per position, one per hypothesis: 5 taps from the scores, 2 x 9 samples from a window of 22 scores, all channels
// Thread t of a warp (g = t / 4, q = t % 4) owns, in every 16 x 16 tile, rows {g, g + 8} x columns {2q, 2q + 1, 2q + 8, 2q + 9}: the layout of
// the tensor-core instruction's result.
#include "sph_common.h"

namespace {

template <int W> struct Cfg : Geo<W> {
  using G = Geo<W>; static constexpr int NT = G::NT;
  static constexpr int S = G::F_B, VW = S + G::S_B, VA = VW + G::WP * 4, AB = VA + G::WP * 4 + 128, PX = AB + 16, BYTES = PX + (NT > 8 ? 256 : 0);
  static_assert(W != 128 || BYTES <= 82944, "two blocks per SM of an Orin (measured: 82944 bytes run in pairs, 83088 do not)");
  static_assert(NT <= 9, "the partial sums need the space of the features");
};

struct KArgs { SphMatch2Args a; Packed k; float qk, q0; int qsat; };              // outputs of ex: value * qk + q0 (INT8: q0 = QM), qsat: clamp to the INT8 range

template <int OP> __device__ __forceinline__ float op2(float a, float b) { return OP ? fmaxf(a, b) : a + b; }
// 8 threads (g) x 4 values -> the complete result of ONE of the 4 columns per thread (index co = 2 * (g & 1) + (g >> 1 & 1)); 4 shuffles instead of 12
template <int OP> __device__ __forceinline__ float reduce4(const float (&s)[4], int t) {
  const bool a = t & 4, b = t & 8;
  const float x0 = shx(a ? s[0] : s[2], 4), x1 = shx(a ? s[1] : s[3], 4), k0 = op2<OP>(a ? s[2] : s[0], x0), k1 = op2<OP>(a ? s[3] : s[1], x1);
  const float k = op2<OP>(b ? k1 : k0, shx(b ? k0 : k1, 8));
  return op2<OP>(k, shx(k, 16));
}
// probability with its column in the low 8 bits of the mantissa (15 bits of the value stay): one max instruction = arg-max, first index among equals
__device__ __forceinline__ float tag(float p, int inv_index) { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(fbits(p)), "r"(0xFFFFFF00u), "r"(inv_index)); return ubits(r); }
__device__ __forceinline__ int tagged(float v) { return 255 - (int)(fbits(v) & 255u); }

template <int W, int TYPE, int INFMT> __global__ void __launch_bounds__(Geo<W>::T) match2_kernel(const KArgs A) {
  using G = Cfg<W>;
  constexpr int NT = G::NT, WP = G::WP, NS = Slots<NT>::v; constexpr bool FULL = G::FULL;
  extern __shared__ __align__(16) char sm[];
  float* S = (float*)(sm + G::S); float* VA = (float*)(sm + G::VA); float* VW = (float*)(sm + G::VW);       // scores; row factors; per column: dustbin products, after the last pass the factors for the taps
  float* BACK = (float*)sm;                                                       // per column, at the end: the row with the largest share
  float* AB = (float*)(sm + G::AB);
  float4* PM4 = (float4*)sm; float2* PM2 = (float2*)(sm + G::NL * 512);           // last pass: pair maxima, partial row sums (tile_lin(I, J))
  const int tid = threadIdx.x, w = tid >> 5, t = tid & 31, g = t >> 2, q = t & 3, n = blockIdx.y, y = blockIdx.x, H = A.a.H;
  const int J0 = w < 4 ? w : NT + 3 - w, I0 = NT - 1 - J0;                        // tile column / tile row of this warp (long + short per sub-core); I0 = tiles below / left of its diagonal tile
  // other passes: partial row sums of tile (I, J) in the place of the features of column J: slot I - J of 256 bytes (slot 8 elsewhere)
  auto PS = [&](int J, int slot) { return (float2*)(sm + (WP + J * 16) * 128 + slot * 256) + t; };
  float2* PX = (float2*)(sm + G::PX) + t;

  // ---- phase 1
  {
    const int v = tid >= WP, x = tid - (v ? WP : 0); uint32_t o[C / 2];
    if (FULL || x < W) load_norm<TYPE, INFMT>(A.a.in, A.a.n, A.k, H, W, v * A.a.B + n, y, x, o);
    else { UNROLL for (int k = 0; k < C / 2; k++) o[k] = 0u; }
    if (v) store_right(sm, tid, o); else store_left(sm, x, o);
  }
  __syncthreads();

  // ---- phase 2. Entries of this thread in a tile: k[r * 4 + c] = row g + 8 r, column cl[c]; allowed in the diagonal tile: column <= row
  const int cl[4] = {2 * q, 2 * q + 1, 2 * q + 8, 2 * q + 9};
  const int co = ((t >> 2) & 1) * 2 + ((t >> 3) & 1), jo = J0 * 16 + 2 * q + (co >> 1) * 8 + (co & 1);                             // the column this thread owns after reduce4
  const bool colv = FULL || jo < W;                                               // columns of the padding (W not a multiple of 16) take no part
  auto rowv = [&](int I, int r) { return FULL || I * 16 + g + 8 * r < W; };
  auto gather = [&](float v, float (&o)[4]) {                                     // one value per column -> the values of this thread's four columns
    const bool a = t & 4, b = t & 8; const float x = shx(v, 8), x0 = b ? x : v, x1 = b ? v : x, y0 = shx(x0, 4), y1 = shx(x1, 4);
    o[0] = a ? y0 : x0; o[1] = a ? y1 : x1; o[2] = a ? x0 : y0; o[3] = a ? x1 : y1;
  };
  // Tiles of this warp besides the diagonal one: slots 1 - 4 exist for I0 & 4, 5 and 6 for I0 & 2, 7 for I0 & 1. The last three hold zeros otherwise: the passes run over
  // them without a branch, so that all their loads wait together
  const bool n1 = I0 & 1, n2 = I0 & 2, n4 = NT > 4 && (I0 & 4), n8 = NT > 8 && (I0 & 8); const int o5 = 1 + (I0 & 4), o7 = 1 + (I0 & 6);      // tile offsets of the slots 5 and 7
  float k[NS][8], b[4] = {}, mo, kdo;                                                 // k[slot]; b: factors of the thread's four columns; mo, kdo: -log2 maximum, kernel of the dustbin row for the own column
  auto share = [&](const float (&z)[8]) {                                         // this thread's part of the row sums of a tile
    float r0 = z[0] * b[0], r1 = z[4] * b[0]; UNROLL for (int c = 1; c < 4; c++) { r0 = fmaf(z[c], b[c], r0); r1 = fmaf(z[4 + c], b[c], r1); }
    return make_float2(r0, r1);
  };
  auto partial = [&]() {
    const float2 s0 = share(k[0]), s5 = share(k[5]), s6 = share(k[6]), s7 = share(k[7]); float2* d = PS(J0, 0);
    d[0] = s0; if (n2) d[o5 * 32] = s5; if (n2) d[(o5 + 1) * 32] = s6; if (n1) d[o7 * 32] = s7;
    if (n4) { UNROLL for (int u = 1; u < 5; u++) d[u * 32] = share(k[u]); }
    if (NT > 8 && n8) { UNROLL for (int u = 1; u < 8; u++) d[u * 32] = share(k[(7 + u) % NS]); *PX = share(k[15 % NS]); }
  };
  {
    int pl[4], pr[2]; left_quads(g, q, pl); right_words(g, q, pr); const char* rb = sm + (WP + J0 * 16) * 128;
    const uint4 b0[2] = {*(const uint4*)(rb + pr[0]), *(const uint4*)(rb + pr[1])}, b1[2] = {*(const uint4*)(rb + pr[0] + 1024), *(const uint4*)(rb + pr[1] + 1024)};
    auto quads = [&](const char* p, uint4 (&a)[4]) { UNROLL for (int m = 0; m < 4; m++) a[m] = *(const uint4*)(p + pl[m]); };     // p: tile row's features
    float m[4] = {0.f, 0.f, 0.f, 0.f}, mL[4], sum[4];
    UNROLL for (int e = 0; e < 8; e++) k[5][e] = k[6][e] = k[7][e] = 0.f;
    if (w == 0) VA[WP + t] = 0.f;                                                 // two tile rows behind the last one, read together with those zeros
    {                                                                             // the tile right of the diagonal (for the lookups only; zeros right of the last column) and the diagonal tile
      const char* p = sm + J0 * 2048; const bool has = J0 > 0; const int I = has ? J0 - 1 : NT - 1, L = row_len(I), L0 = row_len(J0);
      uint4 a[4], c[4]; float s[8]; quads(has ? p - 2048 : p, a); quads(p, c); tile_scores(a, b0, b1, s); tile_scores(c, b0, b1, k[0]);
      UNROLL for (int e = 0; e < 8; e++) s[e] = has ? s[e] : 0.f;
      store_tile(S + row_base(I) + g * L + (I + 1) * 16 + 2 * q, L, s); store_tile(S + row_base(J0) + g * L0 + J0 * 16 + 2 * q, L0, k[0]);
      UNROLL for (int e = 0; e < 8; e++) { if (!(cl[e & 3] <= g + 8 * (e >> 2) && rowv(J0, e >> 2))) k[0][e] = -1e30f; m[e & 3] = fmaxf(m[e & 3], k[0][e]); }
    }
    pieces<NT>(I0, [&](auto S0, auto N, int o) {
      const int I = J0 + 1 + o; const char* p = sm + I * 2048; int L = row_len(I); float* d = S + row_base(I) + g * L + J0 * 16 + 2 * q;
      UNROLL for (int u = 0; u < N.v; u++) {
        uint4 a[4]; float (&z)[8] = k[S0.v + u]; quads(p + 2048 * u, a); tile_scores(a, b0, b1, z); store_tile(d, L, z); d += 16 * (L + g) - SPHM_GAP; L += 16;
        if (!FULL) { UNROLL for (int e = 0; e < 8; e++) if (!rowv(I + u, e >> 2)) z[e] = -1e30f; }
        UNROLL for (int e = 0; e < 8; e++) m[e & 3] = fmaxf(m[e & 3], z[e]);
      }
    });
    mo = reduce4<1>(m, t) * -L2E; kdo = ex2(mo); gather(mo, mL);
    UNROLL for (int e = 0; e < 8; e++) k[0][e] = ex2(fmaf(k[0][e], L2E, mL[e & 3]));                                               // below 2^-126: zero
    UNROLL for (int c = 0; c < 4; c++) sum[c] = k[0][c] + k[0][4 + c];
    pieces<NT>(I0, [&](auto S0, auto N, int) {
      UNROLL for (int u = 0; u < N.v; u++) { float (&z)[8] = k[S0.v + u]; UNROLL for (int e = 0; e < 8; e++) z[e] = ex2(fmaf(z[e], L2E, mL[e & 3])); UNROLL for (int c = 0; c < 4; c++) sum[c] += z[c] + z[4 + c]; }
    });
    float bo = rcp(reduce4<0>(sum, t) + kdo); if (!colv) bo = 0.f;
    VW[jo] = kdo * bo; gather(bo, b); partial();
  }
  __syncthreads();

  // ---- passes
  float bd = (float)W / (W + 1.f), a; const float fw = (float)W; const int r = q & 1, i = I0 * 16 + g + 8 * r;                      // r: the row this thread owns after a row reduction
  auto rowred = [&](const float (&s)[2]) { float u = r ? s[1] : s[0]; u += shx(r ? s[0] : s[1], 1); u += shx(u, 2); return u; };
  auto total = [&](const float* z) {                                              // sum over all WP rows / columns, by one warp
    float s = 0.f;
    UNROLL for (int e = 0; e < WP; e += 32) { const float4 v = *(const float4*)(z + e + 4 * (t & 7)); float u = (v.x + v.y) + (v.z + v.w); if (e + 32 > WP && e + 4 * (t & 7) >= WP) u = 0.f; s += u; }
    s += shx(s, 1); s += shx(s, 2); s += shx(s, 4); return s;
  };
  const float2* va = (const float2*)VA + J0 * 8 + g;                              // factors of the rows g, g + 8 of tile row J0; next tile row: + 8
  NOUNROLL for (int it = 0; it < A.a.iters - 1; it++) {
    {                                                                             // row part
      const float2 v0 = *PS(I0, 0), v5 = *PS(I0 & 4, I0 & 3), v6 = *PS((I0 & 4) + 1, (I0 & 3) - 1), v7 = *PS(I0 & 6, I0 & 1);        // columns I0, (I0 & 4) + {0, 1}, I0 & 6
      float s[2] = {v0.x, v0.y}; s[0] += n1 ? v7.x : 0.f; s[1] += n1 ? v7.y : 0.f; s[0] += n2 ? v5.x + v6.x : 0.f; s[1] += n2 ? v5.y + v6.y : 0.f;
      if (n4) { const float2* p = PS(0, I0); const float2 v[4] = {p[0], p[224], p[448], p[672]}; UNROLL for (int e = 0; e < 4; e++) { s[0] += v[e].x; s[1] += v[e].y; } }
      if (NT > 8 && n8) { const float2* p = PS(1, I0 - 1); float2 v[8]; v[0] = *PX; UNROLL for (int e = 1; e < 8; e++) v[e] = p[(e - 1) * 224]; UNROLL for (int e = 0; e < 8; e++) { s[0] += v[e].x; s[1] += v[e].y; } }
      a = rcp(rowred(s) + bd); if (!rowv(I0, r)) a = 0.f;
      VA[(I0 * 8 + g) * 2 + r] = a;
      if (I0 == 0) AB[0] = fw * rcp(total(VW) + bd);                              // the factor of the dustbin row, by the warp with the least to do
    }
    __syncthreads();
    {                                                                             // column part
      const float ad = AB[0]; const float2 v0 = va[0], v5 = va[8 * o5], v6 = va[8 * o5 + 8], v7 = va[8 * o7]; float sum[4];
      UNROLL for (int c = 0; c < 4; c++) {
        float s = fmaf(v0.y, k[0][4 + c], v0.x * k[0][c]); s = fmaf(v5.y, k[5][4 + c], fmaf(v5.x, k[5][c], s)); s = fmaf(v6.y, k[6][4 + c], fmaf(v6.x, k[6][c], s)); sum[c] = fmaf(v7.y, k[7][4 + c], fmaf(v7.x, k[7][c], s));
      }
      auto more = [&](auto S0, auto N) {                                          // slots S0 .. = tile offsets 1 ..
        float2 v[N.v]; UNROLL for (int u = 0; u < N.v; u++) v[u] = va[8 + 8 * u];
        UNROLL for (int u = 0; u < N.v; u++) UNROLL for (int c = 0; c < 4; c++) sum[c] = fmaf(v[u].y, k[(S0.v + u) % NS][4 + c], fmaf(v[u].x, k[(S0.v + u) % NS][c], sum[c]));
      };
      if (n4) more(Int<1>{}, Int<4>{});
      if (NT > 8 && n8) more(Int<8>{}, Int<8>{});
      float bo = rcp(fmaf(kdo, ad, reduce4<0>(sum, t))); if (!colv) bo = 0.f;
      gather(bo, b);
      if (I0 == 0) AB[1] = fw * rcp(total(VA) + ad);                              // the factor of the dustbin column
      if (it < A.a.iters - 2) { VW[jo] = kdo * bo; partial(); }
      else {                                                                      // last pass: the products themselves
        VW[jo] = lg2(bo) + mo;                                                    // log2 of (plan / a) = score * log2(e) + VW[column]
        int ci[4]; UNROLL for (int c = 0; c < 4; c++) ci[c] = 255 - J0 * 16 - cl[c];
        auto put = [&](const float (&z)[8], int tl) {
          float p[8], h[4]; UNROLL for (int e = 0; e < 8; e++) p[e] = z[e] * b[e & 3];
          UNROLL for (int e = 0; e < 4; e++) h[e] = fmaxf(tag(p[2 * e], ci[(2 * e) & 3]), tag(p[2 * e + 1], ci[(2 * e + 1) & 3]));
          PM4[tl] = make_float4(h[0], h[1], h[2], h[3]); PM2[tl] = make_float2((p[0] + p[1]) + (p[2] + p[3]), (p[4] + p[5]) + (p[6] + p[7]));
        };
        put(k[0], tile_lin(J0, J0) * 32 + t);
        pieces<NT>(I0, [&](auto S0, auto N, int o) { int I = J0 + 1 + o, tl = tile_lin(I, J0) * 32 + t; UNROLL for (int u = 0; u < N.v; u++) { put(k[S0.v + u], tl); I++; tl += I * 32; } });
      }
    }
    __syncthreads();
    bd = AB[1];
  }

  // ---- read-out, row part: a, best match k1, best match outside k1 +- 2 among whole column pairs (one column next to the window is missing)
  int k1; float v2;
  {
    const int td = tile_lin(I0, 0) * 32 + t; float s[2] = {0.f, 0.f}, best[2] = {0.f, 0.f}, sec[2] = {0.f, 0.f};
    auto take = [&](const float4& h, const float2& v) {
      const float hx[2] = {fmaxf(h.x, h.y), fmaxf(h.z, h.w)}, hn[2] = {fminf(h.x, h.y), fminf(h.z, h.w)}; s[0] += v.x; s[1] += v.y;
      UNROLL for (int e = 0; e < 2; e++) { sec[e] = fmaxf(sec[e], fmaxf(hn[e], fminf(best[e], hx[e]))); best[e] = fmaxf(best[e], hx[e]); }
    };
    take(PM4[td + I0 * 32], PM2[td + I0 * 32]);
    pieces<NT>(I0, [&](auto, auto N, int o) {
      const float4* p = PM4 + td + o * 32; const float2* z = PM2 + td + o * 32; float4 h[N.v]; float2 v[N.v]; UNROLL for (int u = 0; u < N.v; u++) { h[u] = p[u * 32]; v[u] = z[u * 32]; }
      UNROLL for (int u = 0; u < N.v; u++) take(h[u], v[u]);
    });
    a = rcp(rowred(s) + bd); if (!rowv(I0, r)) a = 0.f;
    VA[(I0 * 8 + g) * 2 + r] = a;
    float cand[2]; int kk[2];
    UNROLL for (int e = 0; e < 2; e++) {                                          // the window touches three neighbouring pairs = at most one pair of each thread
      float m = fmaxf(best[e], shx(best[e], 1)); m = fmaxf(m, shx(m, 2)); kk[e] = tagged(m);
      const int d = (tagged(best[e]) >> 1) - (kk[e] >> 1); cand[e] = (unsigned)(d + 1) <= 2u ? sec[e] : best[e];
    }
    k1 = r ? kk[1] : kk[0]; v2 = fmaxf(r ? cand[1] : cand[0], shx(r ? cand[0] : cand[1], 1)); v2 = fmaxf(v2, shx(v2, 2));
  }
  __syncthreads();
  {                                                                               // column part: the row with the largest share of every column
    float mx[4] = {0.f, 0.f, 0.f, 0.f}; const int rj = 255 - J0 * 16 - g;
    auto take = [&](const float (&z)[8], const float2& v, int ri) { UNROLL for (int c = 0; c < 4; c++) mx[c] = fmaxf(fmaxf(mx[c], tag(v.x * z[c], ri)), tag(v.y * z[4 + c], ri - 8)); };
    take(k[0], va[0], rj);
    pieces<NT>(I0, [&](auto S0, auto N, int o) {
      const float2* p = va + 8 * (1 + o); float2 v[N.v]; UNROLL for (int u = 0; u < N.v; u++) v[u] = p[8 * u];
      UNROLL for (int u = 0; u < N.v; u++) take(k[S0.v + u], v[u], rj - (1 + o + u) * 16);
    });
    BACK[jo] = (float)tagged(reduce4<1>(mx, t));
  }

  // ---- taps. This thread: row i, hypothesis hf. Columns in the order c - 2, .. c + 5 (c even) or c + 2 .. c - 5 (c odd): four aligned pairs, which hold the
  // five taps and, around k1, the missing candidate three columns away together with its own taps outside the window
  const int hf = q >> 1; const float* R = S + row_base(I0) + (i & 15) * row_len(I0);
  int c = hf ? tagged(v2) : k1; float p[8]; const bool odd = c & 1; const float sg = odd ? -1.f : 1.f;
  UNROLL for (int e = 0; e < 4; e++) {
    const int P = (c >> 1) + (odd ? 1 - e : e - 1); const float2 s = ((const float2*)R)[P], v = ((const float2*)VW)[P];
    float x0 = ex2(fmaf(s.x, L2E, v.x)), x1 = ex2(fmaf(s.y, L2E, v.y));
    if ((unsigned)(2 * P) > (unsigned)i || (hf && (unsigned)(2 * P - k1 + 2) <= 4u)) x0 = 0.f;
    if ((unsigned)(2 * P + 1) > (unsigned)i || (hf && (unsigned)(2 * P + 1 - k1 + 2) <= 4u)) x1 = 0.f;
    p[2 * e] = odd ? x1 : x0; p[2 * e + 1] = odd ? x0 : x1;
  }
  float conf = (p[0] + p[1]) + p[2] + (p[3] + p[4]), mom = sg * (2.f * (p[4] - p[0]) + (p[3] - p[1]));
  {
    const float px = shx(p[5], 2), cx = shx(p[5] + p[6] + p[7], 2), mx = shx(sg * (3.f * p[5] + 4.f * p[6] + 5.f * p[7]), 2);
    if (hf && px > v2) { c = k1; conf = cx; mom = mx; }
  }
  conf *= a; mom *= a;
  const float fi = (float)i, fc = (float)c, pm = A.a.literal ? (fmaf(conf, fc, mom) + 1e-4f) * rcp(conf + 1e-4f) : conf > 0.f ? fc + mom * rcp(fmaxf(conf, 1e-6f)) : 0.f, disp = fi - pm, occ = 1.f - a * bd;
  const float conf1 = shx(conf, 2), disp1 = shx(disp, 2);                         // the other hypothesis (used by hf = 1)

  // ---- cost samples and channels
  float fine[9], coarse[9]; cost_samples<W, 5>(R, pm, fine, coarse);
  __syncthreads();
  const float lr = fminf(fabsf(BACK[k1] - fi) * 0.25f, 1.f);
  if (!rowv(I0, r)) return;
  const size_t pl = (size_t)H * W, at = (size_t)n * pl + (size_t)y * W + i; const bool m1 = A.a.mode == 1, q8 = A.a.ex_type == SPH_INT8;
  ((__half*)(hf ? A.a.disp2 : A.a.disp0))[at] = __float2half_rn(disp); ((__half*)(hf ? A.a.mass2 : A.a.conf0))[at] = __float2half_rn(conf); if (!hf) ((__half*)A.a.occ0)[at] = __float2half_rn(occ);

  // channels as value * qk + q0. hf = 1: the 23 channels of the second hypothesis, in mode 1 behind 5 channels of the shape (filled by shape_kernel) and 4 of the first
  // match = channels 32 .. 63; hf = 0 (mode 1): channels 0 .. 31 of the joint input (21 .. 31 filled by shape_kernel)
  const float qk = A.qk, q0 = A.q0, kt = 2.f * qk, kc = q0 - qk; float v[32];
  auto samples = [&](float* x, float on) {
    const float ka = kt * on, kb = q0 - on * qk;
    UNROLL for (int e = 0; e < 9; e++) { x[e] = fmaf(sat(fmaf(fine[e], 1.f / 128, 0.5f)), ka, kb); x[9 + e] = fmaf(sat(fmaf(coarse[e], 1.f / 256, 0.5f)), ka, kb); }
  };
  auto second = [&](float* x) {
    const float on = fminf(conf * 20.f, 1.f), ka = kt * on, kb = q0 - on * qk, dd = disp - disp1; samples(x, on);
    x[18] = fmaf(sat(fmaf(dd, 1.f / 64, 0.5f)), ka, kb); x[19] = fmaf(sat(fmaf(dd, 1.f / 12, 0.5f)), ka, kb);
    x[20] = fmaf(sat(conf), kt, kc); x[21] = fmaf(sat(occ - conf1 - conf), kt, kc); x[22] = fmaf(lr, kt, kc);
  };
  auto finish = [&]() { if (A.qsat) { UNROLL for (int e = 0; e < 32; e++) v[e] = fminf(fmaxf(v[e], q0 - 127.f), q0 + 127.f); } };
  auto word = [&](int e) { return pack4(v[e], v[e + 1], v[e + 2], v[e + 3]); };
  if (!m1) {
    second(v); UNROLL for (int e = 23; e < 32; e++) v[e] = q0;
    finish();
    // both threads of a position write the two halves of the same 32 bytes in one instruction (half sectors cost twice the time)
    const float cs = A.a.corr_scale, cc = 0.5f * cs; const __half2 x8 = __floats2half2_rn(cs * fine[8], cc * coarse[8]); uint32_t f4[4], c4[4];
    UNROLL for (int e = 0; e < 4; e++) { f4[e] = asU(__floats2half2_rn(cs * fine[2 * e], cs * fine[2 * e + 1])); c4[e] = asU(__floats2half2_rn(cc * coarse[2 * e], cc * coarse[2 * e + 1])); }
    uint32_t w4[4]; UNROLL for (int e = 0; e < 4; e++) w4[e] = word(4 * e);
    const uint32_t z0 = __shfl_xor_sync(0xffffffffu, hf ? w4[0] : asU(x8), 2);
    if (q8) {
      UNROLL for (int e = 1; e < 4; e++) w4[e] = __shfl_xor_sync(0xffffffffu, w4[e], 2);
      ((uint4*)A.a.ex)[at * 2 + hf] = hf ? make_uint4(word(16), word(20), 0u, 0u) : make_uint4(z0, w4[1], w4[2], w4[3]);
    }
    if (A.a.corr_format != SPH_LINEAR) {
      ((uint4*)A.a.corr1)[at * 2 + hf] = hf ? make_uint4(z0 & 0xFFFFu, 0u, 0u, 0u) : make_uint4(f4[0], f4[1], f4[2], f4[3]);
      ((uint4*)A.a.corr2)[at * 2 + hf] = hf ? make_uint4(z0 >> 16, 0u, 0u, 0u) : make_uint4(c4[0], c4[1], c4[2], c4[3]);
    } else if (!hf) {
      __half *d1 = (__half*)A.a.corr1 + ((size_t)n * 9 * H + y) * W + i, *d2 = (__half*)A.a.corr2 + ((size_t)n * 9 * H + y) * W + i;
      UNROLL for (int e = 0; e < 9; e++) { const uint32_t u = e == 8 ? asU(x8) : f4[e >> 1], z = e == 8 ? asU(x8) >> 16 : c4[e >> 1]; *(uint16_t*)(d1 + e * pl) = (uint16_t)(e & 1 ? u >> 16 : u); *(uint16_t*)(d2 + e * pl) = (uint16_t)(e & 1 ? z >> 16 : z); }
    }
  } else {
    if (hf) {
      const float ch = fminf(fmaxf(conf1, 0.01f), 0.99f), oh = fminf(fmaxf(occ, 0.01f), 0.99f), kl = LN2 / 4.6f * qk;
      UNROLL for (int e = 0; e < 5; e++) v[e] = q0;
      v[5] = fmaf(sat(conf1), kt, kc); v[6] = fmaf(sat(occ), kt, kc); v[7] = fmaf(lg2(ch) - lg2(1.f - ch), kl, q0); v[8] = fmaf(lg2(oh) - lg2(1.f - oh), kl, q0); second(v + 9);
    } else {
      A.a.work[at] = disp; samples(v, 1.f); v[18] = fmaf(disp, qk / 64.f, q0); v[19] = fmaf(sin2pi(disp), qk, q0); v[20] = fmaf(cos2pi(disp), qk, q0); if (q8) v[18] = fminf(v[18], q0 + 127.f);
      UNROLL for (int e = 21; e < 32; e++) v[e] = q0;
    }
    finish();
    if (q8) {                                                                     // hf = 0 holds slice 0, hf = 1 slice 1: exchange halves, then whole sectors again
      uint32_t lo[4], hi[4], x[4]; UNROLL for (int e = 0; e < 4; e++) { lo[e] = word(4 * e); hi[e] = word(16 + 4 * e); x[e] = __shfl_xor_sync(0xffffffffu, hf ? lo[e] : hi[e], 2); }
      const size_t a0 = ((size_t)(2 * n) * pl + (size_t)y * W + i) * 2 + hf; const uint4 X = make_uint4(x[0], x[1], x[2], x[3]);
      ((uint4*)A.a.ex)[a0] = hf ? X : make_uint4(lo[0], lo[1], lo[2], lo[3]); ((uint4*)A.a.ex)[a0 + 2 * pl] = hf ? make_uint4(hi[0], hi[1], hi[2], hi[3]) : X;
    }
  }
  if (!q8 && (hf || m1)) {                                                        // FP16 channels: 16 at a time, linear or C/16
    const int nc = m1 ? 64 : 23, s0 = m1 ? 2 * hf : 0, slices = m1 ? 4 : 2;
    UNROLL for (int m = 0; m < 2; m++) {
      const float* x = v + 16 * m; const int nv = min(nc - 16 * (s0 + m), 16);
      if (A.a.ex_format == SPH_LINEAR) { __half* d = (__half*)A.a.ex + ((size_t)n * nc + 16 * (s0 + m)) * pl + (size_t)y * W + i; UNROLL for (int e = 0; e < 16; e++) if (e < nv) d[e * pl] = __float2half_rn(x[e]); }
      else {
        uint32_t u[8]; UNROLL for (int e = 0; e < 8; e++) u[e] = asU(__floats2half2_rn(x[2 * e], x[2 * e + 1]));                                                    // channels 23 .. 31 are zero
        uint4* d = (uint4*)A.a.ex + (((size_t)n * slices + s0 + m) * pl + (size_t)y * W + i) * 2; d[0] = make_uint4(u[0], u[1], u[2], u[3]); d[1] = make_uint4(u[4], u[5], u[6], u[7]);
      }
    }
  }
}

// mode 1, after match2_kernel: channels 21 .. 36 = clipped differences of the disparity to 16 neighbours (distance 1: / 2, distance 3: / 4), replicated borders.
// They share 16-byte words with channels of the first kernel: read, insert, write. One thread per position.
__global__ void shape_kernel(const KArgs A, int W) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, n = blockIdx.z, H = A.a.H; if (x >= W) return;
  const float* D = A.a.work + (size_t)n * H * W; const size_t pl = (size_t)H * W; const float d = D[(size_t)y * W + x], qk = A.qk, q0 = A.q0;
  auto at = [&](int dy, int dx) { const int yy = min(max(y + dy, 0), H - 1), xx = min(max(x + dx, 0), W - 1); return D[(size_t)yy * W + xx] - d; };
  float v[16]; int m = 0;
  UNROLL for (int e = 0; e < 9; e++) if (e != 4) {
    v[m] = fmaf(fminf(fmaxf(at(e / 3 - 1, e % 3 - 1), -2.f), 2.f), 0.5f * qk, q0); v[8 + m] = fmaf(fminf(fmaxf(at(3 * (e / 3 - 1), 3 * (e % 3 - 1)), -4.f), 4.f), 0.25f * qk, q0); m++;
  }
  if (A.qsat) { UNROLL for (int e = 0; e < 16; e++) v[e] = fminf(fmaxf(v[e], q0 - 127.f), q0 + 127.f); }
  if (A.a.ex_type == SPH_INT8) {
    uint4* d0 = (uint4*)A.a.ex + ((size_t)(2 * n) * pl + (size_t)y * W + x) * 2 + 1; uint4* d1 = (uint4*)A.a.ex + ((size_t)(2 * n + 1) * pl + (size_t)y * W + x) * 2; uint4 a = *d0, b = *d1;
    a.y = (a.y & 0xFFu) | (pack4(Q0, v[0], v[1], v[2]) & 0xFFFFFF00u); a.z = pack4(v[3], v[4], v[5], v[6]); a.w = pack4(v[7], v[8], v[9], v[10]); *d0 = a;                        // channels 20 .. 31
    b.x = pack4(v[11], v[12], v[13], v[14]); b.y = (b.y & 0xFFFFFF00u) | (pack4(v[15], Q0, Q0, Q0) & 0xFFu); *d1 = b;                                                         // channels 32 .. 39
  } else if (A.a.ex_format == SPH_LINEAR) { __half* o = (__half*)A.a.ex + ((size_t)n * 64 + 21) * pl + (size_t)y * W + x; UNROLL for (int e = 0; e < 16; e++) o[e * pl] = __float2half_rn(v[e]); }
  else { __half* o1 = (__half*)A.a.ex + (((size_t)n * 4 + 1) * pl + (size_t)y * W + x) * 16; UNROLL for (int e = 0; e < 11; e++) o1[5 + e] = __float2half_rn(v[e]); __half* o2 = o1 + pl * 16; UNROLL for (int e = 11; e < 16; e++) o2[e - 11] = __float2half_rn(v[e]); }
}

template <int W, int TYPE, int INFMT> int go(const KArgs& a, cudaStream_t s, bool prepare) {
  auto* f = match2_kernel<W, TYPE, INFMT>;
  if (prepare) {
    int carve = 100;                                                              // all of the L1 as shared memory: room for two blocks per SM
    const int r = (int)cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<W>::BYTES);
    return r ? r : (int)cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
  }
  f<<<dim3(a.a.H, a.a.B), Geo<W>::T, Cfg<W>::BYTES, s>>>(a);
  if (a.a.mode == 1) shape_kernel<<<dim3((W + 127) / 128, a.a.H, a.a.B), W < 128 ? W : 128, 0, s>>>(a, W);
  return (int)cudaGetLastError();
}
template <int W> int by_in(const KArgs& a, int type, int inf, cudaStream_t s, bool prep) {
  if (type == SPH_INT8 && inf == SPH_CHW32) return go<W, SPH_INT8, SPH_CHW32>(a, s, prep);
  if (type == SPH_HALF && inf == SPH_CHW16) return go<W, SPH_HALF, SPH_CHW16>(a, s, prep);
  if (type == SPH_HALF && inf == SPH_LINEAR) return go<W, SPH_HALF, SPH_LINEAR>(a, s, prep);
  return -3;
}
int dispatch(const KArgs& a, int W, int type, int inf, cudaStream_t s, bool prep) {
  if (W == 128) return by_in<128>(a, type, inf, s, prep);
#ifndef SPHM_ONLY128
  if (W == 144) return by_in<144>(a, type, inf, s, prep);
  if (W == 72) return by_in<72>(a, type, inf, s, prep);
  if (W == 64) return by_in<64>(a, type, inf, s, prep);
#endif
  return -1;
}
}  // namespace

int sph_match2_launch(const SphMatch2Args& a, int W, int in_type, int in_format, cudaStream_t stream) {
  if (a.iters < 2 || a.mode < 0 || a.mode > 1 || (a.mode == 1 && !a.work)) return -4;
  KArgs k; k.a = a; pack_norm(a.n, k.k); const bool q = a.ex_type == SPH_INT8;
  k.qk = q ? 1.f / a.ex_scale : 1.f; k.q0 = q ? QM : 0.f; k.qsat = q && k.qk > 127.01f;
  return dispatch(k, W, in_type, in_format, stream, false);
}

int sph_match2_prepare(int W) {
  if (W == 0) {
    int r = 0;
    for (int w : {128, 144, 72, 64}) { const int e = sph_match2_prepare(w); if (e != -1) r |= e; }
    return r;
  }
  static const int in[][2] = {{SPH_INT8, SPH_CHW32}, {SPH_HALF, SPH_CHW16}, {SPH_HALF, SPH_LINEAR},
  };
  KArgs a = {}; int rc = 0;
  for (auto& i : in) { const int r = dispatch(a, W, i[0], i[1], 0, true); if (r) rc = r; }
  return rc;
}
