// Input side of the refiner with its two 3 x 3 layers, everything between the inputs and the first layer of the U-Net in 8-bit products with ONE STEP PER CELL found at run time:
//   h  = relu(W0 * d + b0) - relu(b0)      3 x 3 convolution of the disparity (zeros outside), 96 channels, s8                                    k_dh
//   df = W2 * h                            3 x 3, 96 -> 96, s8; the value at zero disparity is left out here (it is in the bias of the next layer) k_dc
//   cat = relu(X (df | c1 | c2 | ctx | co) + bx), 256 channels, u8; state tanh(ctx), s8 1/127                                                     k_rin
//   x2 = C * cat + b                       3 x 3, 256 -> 128; half of the thread blocks compute the outputs 0-63, half 64-127                       k_c2
// Outside of the image the hidden values of the disparity branch are 0, i. e. h = -relu(b0): one more line of cells behind every image holds that vector.
#include "tail_residual_block.cuh"
#include "tail_refiner_input.cuh"

#ifndef SG_DY
#define SG_DY CHUNKS         // UNROLL: no register copies between the lines, three times the code
#endif

namespace sa {

template <int HW, int K> DFI void ldn1(const char* p, uint32_t (*a)[4], int hf) { a[K >> 1][2 * (K & 1) + hf] = ldgi<(K >> 1) * HW * 32 + (K & 1) * 16>(p); }
template <int HW, int K0, int K1> struct LdN { DFI static void go(const char* p, uint32_t (*a)[4], int hf) { ldn1<HW, K0>(p, a, hf); LdN<HW, K0 + 1, K1>::go(p, a, hf); } };
template <int HW, int K1> struct LdN<HW, K1, K1> { DFI static void go(const char*, uint32_t (*)[4], int) {} };
// step of a cell (fp16 inverse) from the largest value of the thread
DFI half2 cell_inv(half2 m, float lev, float& s) {
  m = __hmax2(m, h2(sx(u2(m), 1))); m = __hmax2(m, h2(sx(u2(m), 2))); const half v = __float2half(lev * rcp(fmaxf(fmaxf(__low2float(m), __high2float(m)), 0.004f))); s = rcp(__half2float(v)); return __half2half2(v);
}

// 16-bit products with 32-bit sums on the tensor cores: inputs = the nine cells around (0 .. 8), 1 (9). Weights: B operands of 12 output blocks (6 groups of 512 bytes, held in registers), relu(b0) as fp16 pairs [12][j] (1 group);
// one line of cells more per image (stride HW + W), its first cell holds the vector
constexpr int G_DH = 7;
template <int H, int W>
__global__ __launch_bounds__(256) void k_dh(const half* d, char* o, float* st, const uint4* wt, int N) {
  constexpr int HW = H * W, HS = HW + W, PER = HW / 16 + 1; const int t = threadIdx.x & 31, j = t & 3, r = t >> 2; uint32_t b[12][2], c[12];
  UNROLL for (int g = 0; g < 6; ++g) { const uint4 v = ldw(wt + g * 32 + t); b[2 * g][0] = v.x; b[2 * g][1] = v.y; b[2 * g + 1][0] = v.z; b[2 * g + 1][1] = v.w; }
  UNROLL for (int g = 0; g < 3; ++g) { const uint4 v = ldw(wt + 6 * 32 + g * 4 + j); c[4 * g] = v.x; c[4 * g + 1] = v.y; c[4 * g + 2] = v.z; c[4 * g + 3] = v.w; }
  for (int u = blockIdx.x * 8 + (threadIdx.x >> 5); u < N * PER; u += gridDim.x * 8) {
    const int img = u / PER, q = u % PER, y = q / (W / 16), x0 = (q % (W / 16)) * 16 + r; const bool ext = q == PER - 1; const half* p = d + img * HW + y * W + x0; uint32_t a[4];
    UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int k = 0; k < 2; ++k) {
      half v[2]; UNROLL for (int i = 0; i < 2; ++i) {
        const int e = 8 * k + 2 * j + i, l = e / 3, dy = l - 1, dx = e - 3 * l - 1 + 8 * hf, yy = y + dy, xx = x0 + dx; const bool in = !ext && e < 9 && yy >= 0 && yy < H && xx >= 0 && xx < W;
        v[i] = in ? p[dy * W + dx] : __float2half(e == 9 && !ext ? 1.f : 0.f);
      }
      a[2 * k + hf] = u2(__halves2half2(v[0], v[1]));
    }
    uint32_t h[2][12]; half2 m[2] = {h2(0u), h2(0u)};
    UNROLL for (int n = 0; n < 12; ++n) {
      float z[4] = {0.f, 0.f, 0.f, 0.f}; mma(z, a[0], a[1], a[2], a[3], b[n][0], b[n][1]);
      UNROLL for (int hf = 0; hf < 2; ++hf) { h[hf][n] = u2(__hsub2(__hmax2(h2(pk(z[2 * hf], z[2 * hf + 1])), h2(0u)), h2(c[n]))); m[hf] = __hmax2(m[hf], habs2(h[hf][n])); }
    }
    UNROLL for (int hf = 0; hf < 2; ++hf) {
      const int cell = y * W + x0 + 8 * hf; float s; const half2 inv = cell_inv(m[hf], 127.f, s); char* w = o + (static_cast<long long>(img) * 3 * HS + cell) * 32 + 4 * j;
      UNROLL for (int k = 0; k < 6; ++k) *reinterpret_cast<uint32_t*>(w + (k >> 1) * HS * 32 + (k & 1) * 16) = q_s8(h[hf][2 * k], h[hf][2 * k + 1], inv);
      if (!j) st[img * HS + cell] = s;
    }
  }
}

// 3 x 3 convolution with KB blocks of 32 inputs (8 bit with one step per cell) and NB blocks of 8 outputs per launch; U: u8 inputs. EXT: cells outside of the image = the cell behind the image's last line, else zeros
//   weights: constants {k[2], b[2]} (fp32) per output block and j (NB / 8 groups) | start values | [dx][dy][k][n / 2]
template <int KQ, int NB> struct CL { static constexpr int MG = (NB + 7) / 8, WC = MG + 1, END = WC + 9 * KQ * NB / 2; };
template <int KQ, int NB, bool U, bool EXT, int HS, int H, int W, typename OUT>
DFI void conv33(const char* a_, const float* sa_, int img, int row, int x0, int j, WA wa, uint32_t kb, const uint32_t (&mg)[4], OUT out) {
  constexpr int TG = 2, HW = H * W; float z[TG][NB][4], c0[TG][2] = {};
  UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < NB; ++n) UNROLL for (int i = 0; i < 4; ++i) z[g][n][i] = 0.f;
  const int cell = row * W + x0; const char* ap = a_ + (static_cast<long long>(img) * KQ * HS + cell) * 32 + 4 * j; const float* sp = sa_ + img * HS + cell; uint32_t a[TG][KQ][4]; float s[TG][2];
  auto get = [&](bool ok, int o, int g, int hf) { o = ok ? o : EXT ? HW - cell : 0; LdN<HS, 0, 2 * KQ>::go(ap + o * 32, a[g], hf); const float v = sp[o]; s[g][hf] = ok || EXT ? v : 0.f; };
  CHUNKS for (int dx = 0; dx < 3; ++dx) {
    bool in[2]; UNROLL for (int hf = 0; hf < 2; ++hf) { const int x = x0 + 8 * hf + dx - 1; in[hf] = x >= 0 && x < W; get(in[hf] && row > 0, 8 * hf + dx - 1 - W, 0, hf); }
    SG_DY for (int dy = 0; dy < 3; ++dy) {
      UNROLL for (int hf = 0; hf < 2; ++hf) get(in[hf] && (dy < 2 || row + 2 < H), 8 * hf + dx - 1 + dy * W, 1, hf);
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) c0[g][hf] += s[g][hf];
      const WA wt_ = wa + (CL<KQ, NB>::WC + (dx * 3 + dy) * (KQ * NB / 2)) * 512;
      UNROLL for (int n = 0; n < NB; n += 2) {
        int e[TG][2][4];
        UNROLL for (int k = 0; k < KQ; ++k) {
          uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wt_ + (k * (NB / 2) + n / 2) * 512);
          UNROLL for (int g = 0; g < TG; ++g) { if (k == 0) { mm0<U>(e[g][0], a[g][k], b0, b1, mg); mm0<U>(e[g][1], a[g][k], b2, b3, mg); } else { mm<U>(e[g][0], a[g][k], b0, b1); mm<U>(e[g][1], a[g][k], b2, b3); } }
        }
        UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int b = 0; b < 2; ++b) UNROLL for (int i = 0; i < 4; ++i) fmat(z[g][n + b][i], __int_as_float(e[g][b][i]), s[g][i >> 1]);
      }
      UNROLL for (int k = 0; k < KQ; ++k) UNROLL for (int i = 0; i < 4; ++i) a[0][k][i] = a[1][k][i];
      s[0][0] = s[1][0]; s[0][1] = s[1][1];
    }
  }
  UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) c0[g][hf] *= -MAGF;
  uint32_t h[TG][2][NB];
  UNROLL for (int n = 0; n < NB; ++n) { const K4 c = ldk4(kb + n * 64); UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) h[g][hf][n] = pk(fmaf(z[g][n][2 * hf] + c0[g][hf], c.a0, c.b0), fmaf(z[g][n][2 * hf + 1] + c0[g][hf], c.a1, c.b1)); }
  UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) out(h[g][hf], cell + g * W + 8 * hf);
}
#define CONV_HEAD(KQ, NB, WT) \
  extern __shared__ __align__(16) uint4 sh[]; const int t = threadIdx.x & 31, w = threadIdx.x >> 5, j = t & 3, r = t >> 2; const uint4* wc = WT; \
  for (int g = w; g < ST_SHARED_GROUPS((CL<KQ, NB>::WC), (CL<KQ, NB>::END)); g += SG_W) sh[g * 32 + t] = ldw(wc + g * 32 + t); \
  __syncthreads(); const WA wa = ST_WADDR(wc, sh, (CL<KQ, NB>::WC)); const uint32_t kb = static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + 16 * j; \
  uint32_t mg[4]; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(mg[0]), "=r"(mg[1]), "=r"(mg[2]), "=r"(mg[3]) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + CL<KQ, NB>::MG * 512));

template <int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_dc(const char* a, const float* sa_, char* o, float* so, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 32, RW = W / 16; CONV_HEAD(3, 12, wt)
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    const int img = u / PER, q = u % PER;
    conv33<3, 12, false, true, HW + W, H, W>(a, sa_, img, 2 * (q / RW), (q % RW) * 16 + r, j, wa, kb, mg, [&](const uint32_t (&h)[12], int cell) {
      half2 m = habs2(h[0]); UNROLL for (int n = 1; n < 12; ++n) m = __hmax2(m, habs2(h[n]));
      float s; const half2 inv = cell_inv(m, 127.f, s); char* p = o + (static_cast<long long>(img) * 3 * HW + cell) * 32 + 4 * j;
      UNROLL for (int k = 0; k < 6; ++k) *reinterpret_cast<uint32_t*>(p + (k >> 1) * HW * 32 + (k & 1) * 16) = q_s8(h[2 * k], h[2 * k + 1], inv);
      if (!j) so[img * HW + cell] = s;
    });
  }
}
// FO = F16HWC: fp16 | Q8S: s8 with two steps per cell (channels 0-63, 64-127: so[N][2][H][W])
template <int FO, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_c2(const char* a, const float* sa_, char* o, float* so, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 32, RW = W / 16; const int half_ = blockIdx.x & 1; CONV_HEAD(8, 8, (wt + half_ * CL<8, 8>::END * 32))
  CHUNKS for (int u = (blockIdx.x >> 1) * SG_W + w; u < N * PER; u += (gridDim.x >> 1) * SG_W) {
    const int img = u / PER, q = u % PER;
    conv33<8, 8, true, false, HW, H, W>(a, sa_, img, 2 * (q / RW), (q % RW) * 16 + r, j, wa, kb, mg, [&](const uint32_t (&h)[8], int cell) {
      if constexpr (FO == F16HWC) { char* p = const_cast<char*>(Word<FO>::template at<16>(o, img, HW, cell, j)) + half_ * 128; UNROLL for (int k = 0; k < 4; ++k) *reinterpret_cast<uint2*>(p + k * 32) = make_uint2(h[2 * k], h[2 * k + 1]); }
      else {
        half2 m = habs2(h[0]); UNROLL for (int n = 1; n < 8; ++n) m = __hmax2(m, habs2(h[n]));
        float s; const half2 inv = cell_inv(m, 127.f, s); char* p = o + (static_cast<long long>(img * 4 + 2 * half_) * HW + cell) * 32 + 4 * j;
        UNROLL for (int k = 0; k < 4; ++k) *reinterpret_cast<uint32_t*>(p + (k >> 1) * HW * 32 + (k & 1) * 16) = q_s8(h[2 * k], h[2 * k + 1], inv);
        if (!j) so[(img * 2 + half_) * HW + cell] = s;
      }
    });
  }
}

// input stage (k_refin of tail_refiner_input.cuh) with 8-bit tensors inside the node: disparity features s8 + steps -> 256 channels u8 + one step per cell; 16 cells per warp. f as there; state: s8 with the step 1 / 127
// FO: Q8S as described | I8C32, F16HWC: cat as a normal tensor of the engine (so_ = 1 / scale) in o1
template <int FO, int H, int W>
__global__ __launch_bounds__(32 * SR_W, 1) void k_rin(const void* f, const half* c1, const half* c2, const half* lg0, const half* lg1, const char* d, const float* sd, char* o1, float* so1, char* o2, int ff, float sf, const float* sfp, float so_, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 16, RW = W / 16;
  extern __shared__ __align__(16) uint4 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, j = t & 3, r = t >> 2;
  for (int g = w; g < ST_SHARED_GROUPS(RL::C1, RL::END); g += SR_W) sh[g * 32 + t] = ldw(wt + g * 32 + t);
  __syncthreads();
  const WA wa = ST_WADDR(wt, sh, RL::C1); const uint32_t kb = static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + 8 * j; const half2 z0 = h2(0u);
  CHUNKS for (int u = blockIdx.x * SR_W + w; u < N * PER; u += gridDim.x * SR_W) {
    const int img = u / PER, q = u % PER, row = q / RW, x0 = (q % RW) * 16 + 2 * r, cell = row * W + x0;
    uint32_t qc[1][4][4], qa[1][8][4], qd[1][3][4]; Rows rc[1], ra[1], rd[1];
    {   // context: 128 hidden channels
      uint32_t aq[1][2][4], h[1][16][2]; Rows rs[1];
      if (ff == I8C32 || ff == Q8S) {                 // one step of the tensor | one per cell (sfp)
        UNROLL for (int hf = 0; hf < 2; ++hf) { const char* p = Word<I8C32>::template at<8>(f, img, HW, cell + hf, j); UNROLL for (int k = 0; k < 4; ++k) aq[0][k >> 1][2 * (k & 1) + hf] = *reinterpret_cast<const uint32_t*>(p + Word<I8C32>::off(k, HW)); const float v = ff == Q8S ? sfp[img * HW + cell + hf] : sf; rs[0].s[hf] = v * ST_SC; rs[0].c[hf] = v * (ST_SC * -12582912.f); }
      } else { uint32_t v[8][2]; UNROLL for (int hf = 0; hf < 2; ++hf) load_r<8>(ff, f, img, HW, cell + hf, j, z0, v, hf); step_quant<8>(v, rs[0], aq[0]); }
      hidden8<2, 16, SR_OC>(aq, rs, wa + RL::C1 * 512, kb + RL::KC1, h); quant8<16>(h, qc, rc);
    }
    UNROLL for (int n0 = 0; n0 < 16; n0 += SR_OC) {   // tanh(ctx)
      int e[1][SR_OC][4]; prod8<true, 4, SR_OC, 8>(qc, wa + RL::C2 * 512, n0, e);
      UNROLL for (int n = 0; n < SR_OC; n += 2) {
        const KB v[2] = {ldk(kb + RL::KC2 + (n0 + n) * 32), ldk(kb + RL::KC2 + (n0 + n + 1) * 32)};
        UNROLL for (int hf = 0; hf < 2; ++hf) {
          half2 x[2]; UNROLL for (int b = 0; b < 2; ++b) { const half2 y = fin2(e[0][n + b][2 * hf], e[0][n + b][2 * hf + 1], rc[0], hf, v[b]); x[b] = h2(pk(tanh_(__low2float(y)), tanh_(__high2float(y)))); }
          *reinterpret_cast<uint32_t*>(const_cast<char*>(Word<I8C32>::template at<16>(o2, img, HW, cell + hf, j)) + Word<I8C32>::off((n0 + n) / 2, HW)) = to_i8_scaled(x[0], x[1], hc2(127.f));
        }
      }
    }
    {   // correlation samples (2 x 96 hidden channels) and the two logits (64)
      uint32_t h[1][32][2];
      UNROLL for (int c = 0; c < 2; ++c) {
        uint32_t a[1][2][2]; const half* p = (c ? c2 : c1) + (static_cast<long long>(img) * 9 + 2 * j) * HW + cell; const uint32_t v0 = *reinterpret_cast<const uint32_t*>(p), v1 = *reinterpret_cast<const uint32_t*>(p + HW), v2 = j ? 0u : *reinterpret_cast<const uint32_t*>(p + 8 * HW);
        a[0][0][0] = __byte_perm(v0, v1, 0x5410u); a[0][0][1] = __byte_perm(v0, v1, 0x7632u); a[0][1][0] = v2 & 0xffffu; a[0][1][1] = v2 >> 16;
        lin_h<1, 12, 32>(a, wa + (c ? RL::B1 : RL::A1) * 512, kb + RL::BA + c * 384, h, 12 * c);
      }
      uint32_t a[1][4][2];
      UNROLL for (int hf = 0; hf < 2; ++hf) {
        const int x = x0 + hf; half v[6];
        UNROLL for (int e = 0; e < 6; ++e) {                                  // inputs 2 j, 2 j + 1, 8 + 2 j, 9 + 2 j, 16, 17: plane k / 9, line k / 3 % 3, column k % 3
          const int k = 8 * (e >> 1) + 2 * j + (e & 1), pl = k >= 9, m = k - 9 * pl, dy = m / 3, y = row + dy - 1, xx = x + (m - 3 * dy) - 1; const bool in = k < 18 && y >= 0 && y < H && xx >= 0 && xx < W;
          v[e] = in ? (pl ? lg1 : lg0)[img * HW + y * W + xx] : __float2half(0.f);
        }
        a[0][0][hf] = u2(__halves2half2(v[0], v[1])); a[0][1][hf] = u2(__halves2half2(v[2], v[3])); a[0][2][hf] = u2(__halves2half2(v[4], v[5])); a[0][3][hf] = 0u;
      }
      lin_h<2, 8, 32>(a, wa + RL::O1 * 512, kb + RL::BA + 768, h, 24);
      quant8<32>(h, qa, ra);
    }
    UNROLL for (int hf = 0; hf < 2; ++hf) { LdN<HW, 0, 6>::go(d + (static_cast<long long>(img) * 3 * HW + cell + hf) * 32 + 4 * j, qd[0], hf); const float s = sd[img * HW + cell + hf] * ST_SC; rd[0].s[hf] = s; rd[0].c[hf] = s * -12582912.f; }
    uint32_t z[1][32][2];
    CHUNKS for (int n0 = 0; n0 < 32; n0 += 32) UNROLL for (int n1 = 0; n1 < 32; n1 += SR_OC) {
      uint32_t y[1][SR_OC][2];
      UNROLL for (int n = 0; n < SR_OC; ++n) { const KB v = ldk(kb + RL::KX + (n1 + n) * 32); y[0][n][0] = y[0][n][1] = u2(v.b); }
      acc_out<4, true, SR_OC, 16>(qc, rc, wa + RL::XC * 512, kb + RL::KX, n1, y); acc_out<8, true, SR_OC, 16>(qa, ra, wa + RL::XA * 512, kb + RL::KX + 1024, n1, y); acc_out<3, false, SR_OC, 16>(qd, rd, wa + RL::XD * 512, kb + RL::KX + 2048, n1, y);
      UNROLL for (int n = 0; n < SR_OC; ++n) UNROLL for (int hf = 0; hf < 2; ++hf) z[0][n1 + n][hf] = y[0][n][hf];
    }
    if constexpr (FO != Q8S) UNROLL for (int hf = 0; hf < 2; ++hf) {
      char* p = const_cast<char*>(Word<FO>::template at<32>(o1, img, HW, cell + hf, j)); const half2 f = hc2(so_);
      UNROLL for (int k = 0; k < 16; ++k) {
        const half2 v0 = __hmax2(h2(z[0][2 * k][hf]), z0), v1 = __hmax2(h2(z[0][2 * k + 1][hf]), z0);
        if constexpr (FO == I8C32) *reinterpret_cast<uint32_t*>(p + Word<FO>::off(k, HW)) = to_i8(__hmul2(v0, f), __hmul2(v1, f)); else *reinterpret_cast<uint2*>(p + Word<FO>::off(k, HW)) = make_uint2(u2(v0), u2(v1));
      }
    } else UNROLL for (int hf = 0; hf < 2; ++hf) {
      half2 m = z0; UNROLL for (int n = 0; n < 32; ++n) m = __hmax2(m, h2(z[0][n][hf]));
      float s; const half2 inv = cell_inv(m, 255.f, s); char* p = const_cast<char*>(Word<I8C32>::template at<32>(o1, img, HW, cell + hf, j));
      UNROLL for (int k = 0; k < 16; ++k) *reinterpret_cast<uint32_t*>(p + Word<I8C32>::off(k, HW)) = q_u8(z[0][2 * k][hf], z[0][2 * k + 1][hf], inv);
      if (!j) so1[img * HW + cell + hf] = s;
    }
  }
}

template __global__ void k_dh<ROWS0, 128>(const half*, char*, float*, const uint4*, int);
template __global__ void k_dc<ROWS0, 128>(const char*, const float*, char*, float*, const uint4*, int);
template __global__ void k_c2<Q8S, ROWS0, 128>(const char*, const float*, char*, float*, const uint4*, int);
#define G_(FO) template __global__ void k_rin<FO, ROWS0, 128>(const void*, const half*, const half*, const half*, const half*, const char*, const float*, char*, float*, char*, int, float, const float*, float, const uint4*, int);
G_(Q8S) G_(I8C32) G_(F16HWC)
#undef G_

}  // namespace sa
