// See include/depth_estimation_ros2/fast_jpeg.hpp.
#include "depth_estimation_ros2/fast_jpeg.hpp"

#include <opencv2/core/hal/intrin.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <thread>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace depth_estimation {
namespace {

// the file's order of the coefficients -> row * 8 + column
constexpr uint8_t kZig[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                              35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

inline uint64_t Be64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return __builtin_bswap64(v);
}
inline int Extend(uint32_t bits, int size) {                                   // the value of `size` extra bits
  const int v = static_cast<int>(bits), half = 1 << (size - 1);
  return v < half ? v - (1 << size) + 1 : v;
}

// An entry of a look-up table. Bits 0-5: how many bits it uses up; kFull: the extra bits were inside the looked-up bits, the value is in bits 16-31; else
// kPart: the size of the extra bits is in bits 16-31; kEnd: end of the block. Bits 8-12: zero coefficients before this one. 0: a longer code.
constexpr uint32_t kFull = 64, kPart = 128, kEnd = 1u << 13, kSkip = 1u << 14;

// The sum of the sizes of a block's coefficients (multiplied by the quantisation). Up to kCalm no step of the DCT leaves 16 bits, so the library's plain and
// vector versions and the ones here give the same numbers. Beyond it (rare: very strong texture) the block goes through the plain version, which
// checks its steps (IdctChecked). Beyond kWild it is no picture.
constexpr int32_t kCalm = 5900, kWild = 16383;
constexpr uint8_t kCheck = 128;                                                // in last_: such a block
constexpr uint8_t kPixels = 1, kColour = 2;                                    // in need_

// the integer DCT's constants (13 fraction bits)
constexpr int F0298 = 2446, F0390 = 3196, F0541 = 4433, F0765 = 6270, F0899 = 7373, F1175 = 9633, F1501 = 12299, F1847 = 15137, F1961 = 16069, F2053 = 16819,
              F2562 = 20995, F3072 = 25172;

}  // namespace

bool FastJpeg::Table::Build(bool dc) {
  look.fill(0);
  int code = 0, at = 0;
  for (int len = 1; len <= 16; ++len) {
    delta[len] = at - code;
    for (int i = 0; i < count[len - 1]; ++i, ++code, ++at) {
      if (code >= (1 << len) || at >= values) return false;
      const int sym = value[at], size = sym & 15, run = sym >> 4;
      if (dc ? sym > 11 : size > 10) return false;                             // not a table for 8-bit pictures
      if (len > kLook) continue;
      const int free = kLook - len;                                            // looked-up bits behind the code
      for (int rest = 0; rest < (1 << free); ++rest) {
        uint32_t e;
        if (!dc && size == 0) {
          e = run == 15 ? static_cast<uint32_t>(len) | (16u << 8) | kFull | kSkip : static_cast<uint32_t>(len) | kFull | kEnd;
          if (run != 15 && run != 0) return false;                             // (progressive codes)
        } else if (size <= free) {
          const int v = size == 0 ? 0 : Extend(static_cast<uint32_t>(rest) >> (free - size), size);
          e = static_cast<uint32_t>(len + size) | kFull | (static_cast<uint32_t>(dc ? 0 : run) << 8) | (static_cast<uint32_t>(static_cast<uint16_t>(v)) << 16);
        } else {
          e = static_cast<uint32_t>(len) | kPart | (static_cast<uint32_t>(dc ? 0 : run) << 8) | (static_cast<uint32_t>(size) << 16);
        }
        look[(static_cast<size_t>(code) << free) + rest] = e;
      }
    }
    maxcode[len] = code << (16 - len);                                         // (all codes of this length and below are smaller)
    code <<= 1;
  }
  maxcode[17] = 0x7fffffff;
  return at == values;
}

// The file's headers up to the scan. Only what the cameras' encoder (and OpenCV's) writes is taken.
bool FastJpeg::Header(const uint8_t* d, size_t n, int W, int H, size_t* scan) {
  if (n < 4 || d[0] != 0xFF || d[1] != 0xD8) return No("no JPEG");
  bool jfif = false, frame = false;
  int id[3] = {0, 0, 0};
  bool tab_new[8] = {false, false, false, false, false, false, false, false};
  size_t o = 2;
  while (o + 4 <= n) {
    if (d[o] != 0xFF) return No("unexpected bytes between the segments");
    const int m = d[o + 1];
    if (m == 0xFF) { ++o; continue; }                                          // fill byte
    const size_t len = (static_cast<size_t>(d[o + 2]) << 8) | d[o + 3];
    if (len < 2 || o + 2 + len > n) return No("a segment is cut off");
    const uint8_t* s = d + o + 4;
    const size_t ns = len - 2;
    if (m == 0xE0) {
      jfif = jfif || (ns >= 14 && std::memcmp(s, "JFIF", 5) == 0);
    } else if (m == 0xE1 || m == 0xEE) {
      return No("Exif or Adobe segment");                                      // may turn the picture or change its colours
    } else if (m == 0xDB) {
      for (size_t i = 0; i < ns; i += 65) {
        if (i + 65 > ns || s[i] > 3) return No("quantisation table");          // (16-bit tables as well)
        for (int k = 0; k < 64; ++k) quant_[s[i]][k] = s[i + 1 + k];
        have_quant_[s[i]] = true;
      }
    } else if (m == 0xC4) {
      for (size_t i = 0; i < ns;) {
        if (i + 17 > ns || (s[i] & 0x0F) > 3 || (s[i] >> 4) > 1) return No("Huffman table");
        int c = 0;
        for (int k = 0; k < 16; ++k) c += s[i + 1 + k];
        if (c > 256 || i + 17 + c > ns) return No("Huffman table");
        const bool dc = (s[i] >> 4) == 0;
        Table& t = dc ? dc_[s[i] & 3] : ac_[s[i] & 3];
        if (!t.known || t.values != c || std::memcmp(t.count.data(), s + i + 1, 16) != 0 || std::memcmp(t.value.data(), s + i + 17, c) != 0) {   // (the same in every picture)
          std::memcpy(t.count.data(), s + i + 1, 16);
          std::memcpy(t.value.data(), s + i + 17, c);
          t.values = c;
          t.known = t.Build(dc);
          if (!t.known) return No("Huffman table");
        }
        tab_new[(dc ? 0 : 4) + (s[i] & 3)] = true;
        i += 17 + static_cast<size_t>(c);
      }
    } else if (m == 0xC0) {
      if (frame || ns != 15 || s[0] != 8 || s[5] != 3) return No("not a picture of 3 x 8 bits");
      if (((s[1] << 8) | s[2]) != H || ((s[3] << 8) | s[4]) != W) return No("another size");
      if (s[7] != 0x22 || s[10] != 0x11 || s[13] != 0x11) return No("not 4:2:0");
      for (int c = 0; c < 3; ++c) { id[c] = s[6 + 3 * c]; tq_[c] = s[8 + 3 * c]; if (tq_[c] > 3) return No("quantisation table"); }
      frame = true;
    } else if (m == 0xDA) {
      if (!frame || ns != 10 || s[0] != 3 || s[7] != 0 || s[8] != 63 || s[9] != 0) return No("not one scan of the whole picture");
      if (!jfif && !(id[0] == 1 && id[1] == 2 && id[2] == 3)) return No("unknown colours");
      for (int c = 0; c < 3; ++c) {
        if (s[1 + 2 * c] != id[c]) return No("order of the components");
        td_[c] = s[2 + 2 * c] >> 4; ta_[c] = s[2 + 2 * c] & 15;
        if (td_[c] > 3 || ta_[c] > 3 || !tab_new[td_[c]] || !tab_new[4 + ta_[c]] || !have_quant_[tq_[c]]) return No("a table is missing");
      }
      *scan = o + 2 + len;
      return true;
    } else if (!(m == 0xFE || (m >= 0xE2 && m <= 0xEF))) {                     // comments and notes are skipped; other frames, restart intervals, ... are not taken
      return No("another form of JPEG");
    }
    o += 2 + len;
  }
  return No("no scan");
}

bool FastJpeg::Decode(const uint8_t* data, size_t bytes, int W, int H, uint8_t* bgra, size_t stride, const Helper& helper) {
  if (!Begin(data, bytes, W, H)) return false;
  if (!helper) return Entropy() && Pixels(bgra, stride);
  struct Half {
    std::atomic<bool> taken{false};
    std::promise<bool> result;
  };
  auto half = std::make_shared<Half>();                                        // (a helper that comes too late finds it taken and touches nothing else)
  helper([this, half, bgra, stride, caller = std::this_thread::get_id()] {
    if (std::this_thread::get_id() == caller) return;                          // no other thread to be had: here it would wait for what this one has not begun
    if (half->taken.exchange(true)) return;
    try {
      half->result.set_value(Pixels(bgra, stride));
    } catch (...) {
      half->result.set_exception(std::current_exception());
    }
  });
  const bool read = Entropy();
  const bool drawn = half->taken.exchange(true) ? half->result.get_future().get() : read && Pixels(bgra, stride);
  return read && (drawn || No("values beyond the range in which the library's versions agree"));
}

void FastJpeg::Only(int W, int H, const std::vector<uint8_t>& blocks) {
  need_w_ = W / 16; need_h_ = H / 16;
  need_.assign(static_cast<size_t>(need_w_) * need_h_, 0);
  draw_.assign(need_h_, {});
  dct_.assign(need_h_, {});
  rows_ = 0;
  for (int y = 0; y < need_h_; ++y)
    for (int x = 0; x < need_w_; ++x) {
      if (!blocks.empty() && !blocks.at(static_cast<size_t>(y) * need_w_ + x)) continue;
      need_[static_cast<size_t>(y) * need_w_ + x] |= kPixels;
      for (int b = std::max(y - 1, 0); b <= std::min(y + 1, need_h_ - 1); ++b)                 // the smooth colours reach one pixel into the blocks around
        for (int a = std::max(x - 1, 0); a <= std::min(x + 1, need_w_ - 1); ++a) need_[static_cast<size_t>(b) * need_w_ + a] |= kColour;
      rows_ = std::min(y + 2, need_h_);
    }
  for (int y = 0; y < need_h_; ++y)
    for (int x = 0; x < need_w_; ++x) {
      const uint8_t n = need_[static_cast<size_t>(y) * need_w_ + x];
      auto add = [x](std::vector<Run>& r) { if (!r.empty() && r.back().to == x) r.back().to = x + 1; else r.push_back({x, x + 1}); };
      if (n & kPixels) add(draw_[y]);
      if (n) add(dct_[y]);
    }
}

bool FastJpeg::Begin(const uint8_t* data, size_t bytes, int W, int H) {
  why_ = "";
  ready_.store(0, std::memory_order_relaxed);
  if (W % 32 != 0 || H % 16 != 0 || W < 32 || H < 32 || W > 8192 || H > 8192) return No("a size that is no multiple of 32 x 16");
  for (bool& b : have_quant_) b = false;
  size_t o = 0;
  if (!Header(data, bytes, W, H, &o)) return false;
  W_ = W; H_ = H; mw_ = W / 16; mh_ = H / 16;
  if (mw_ != need_w_ || mh_ != need_h_) Only(W, H, {});                        // the whole picture
  const size_t nb = static_cast<size_t>(mw_) * mh_ * 6;
  if (coef_.size() != nb * 64) { coef_.resize(nb * 64); last_.resize(nb); }
  // the scan without the zero byte behind every 0xFF; it has to end with the end marker
  constexpr size_t kPad = 2048;                                                // more than one block of 16 x 16 pixels can use up
  if (bits_.size() < bytes - o + kPad) bits_.resize(bytes - o + kPad + 65536);
  const uint8_t *s = data + o, *e = data + bytes;
  uint8_t* t = bits_.data();
  for (;;) {
    const uint8_t* f = static_cast<const uint8_t*>(std::memchr(s, 0xFF, e - s));
    if (!f || f + 1 >= e) return No("cut off");
    const size_t c = static_cast<size_t>(f - s);
    if (f[1] == 0) {
      std::memcpy(t, s, c + 1);
      t += c + 1; s = f + 2;
    } else if (f[1] == 0xD9) {
      if (f + 2 != e) return No("bytes behind the end marker");
      std::memcpy(t, s, c);
      t += c;
      break;
    } else {
      return No("a marker inside the picture");
    }
  }
  nbits_ = static_cast<size_t>(t - bits_.data()) * 8;
  std::memset(t, 0, kPad);
  return true;
}

bool FastJpeg::Entropy() {
  struct Leave {                                                               // whoever waits for rows must hear of a failure
    std::atomic<int>& r;
    bool ok = false;
    ~Leave() { if (!ok) r.store(-1, std::memory_order_release); }
  } leave{ready_};
  const uint8_t *p = bits_.data(), *const end = p + nbits_ / 8;
  uint64_t buf = 0;
  int cnt = 0;
  auto refill = [&]() { buf |= Be64(p) >> cnt; p += (63 - cnt) >> 3; cnt |= 56; };          // at least 56 bits: two codes with their extra bits
  auto take = [&](int n) { buf <<= n; cnt -= n; };
  int pred[3] = {0, 0, 0};
  int32_t big = 0;
  static const int kComp[6] = {0, 0, 0, 0, 1, 2};
  int16_t rest[64];                                                            // where the coefficients of the blocks go that nobody needs
  int16_t* row = coef_.data();
  uint8_t* last = last_.data();
  const uint8_t* need = need_.data();
  // the slow way for one code: length and symbol; -1: no such code
  auto symbol = [&](const Table& t) -> int {
    const int32_t top = static_cast<int32_t>(buf >> 48);
    int len = 1;
    while (top >= t.maxcode[len]) ++len;
    if (len > 16) return -1;
    const int sym = t.value[(top >> (16 - len)) + t.delta[len]];
    take(len);
    return sym;
  };
  for (int my = 0; my < rows_; ++my) {
    for (int mx = 0; mx < mw_; ++mx, ++need, row += 6 * 64) {
      if (*need) std::memset(row, 0, 6 * 64 * sizeof(int16_t));
      for (int b = 0; b < 6; ++b) {
        int16_t* const c = *need ? row + 64 * b : rest;
        const int cc = kComp[b];
        const uint16_t* q = quant_[tq_[cc]];
        int32_t sum;
        refill();
        {
          const Table& t = dc_[td_[cc]];
          const uint32_t e = t.look[buf >> (64 - kLook)];
          int v;
          if (e & kFull) {
            v = static_cast<int16_t>(e >> 16);
            take(e & 63);
          } else {
            int size;
            if (e) { take(e & 63); size = e >> 16; }
            else { size = symbol(t); if (size < 0) return No("damaged data"); }
            v = size ? Extend(static_cast<uint32_t>(buf >> (64 - size)), size) : 0;
            take(size);
          }
          pred[cc] += v;
          const int d = pred[cc] * q[0];
          c[0] = static_cast<int16_t>(d);
          sum = std::abs(d);
        }
        const Table& t = ac_[ta_[cc]];
        const uint32_t* const L = t.look.data();
        int k = 1, top = 0;
        bool second = true;                                                    // (the first code behind the DC value needs no refill)
        while (k < 64) {
          if (!second) refill();
          second = !second;
          const uint32_t e = L[buf >> (64 - kLook)];
          int v;
          if (e & kFull) {
            take(e & 63);
            if (e & (kEnd | kSkip)) {
              if (e & kEnd) break;
              k += 16;
              if (k > 63) return No("damaged data");
              continue;
            }
            k += (e >> 8) & 31;
            v = static_cast<int16_t>(e >> 16);
          } else {
            int size;
            if (e) {
              take(e & 63);
              k += (e >> 8) & 31;
              size = e >> 16;
            } else {
              const int sym = symbol(t);
              if (sym < 0) return No("damaged data");
              size = sym & 15;
              if (size == 0) {
                if (sym == 0) break;
                if (sym != 0xF0) return No("damaged data");
                k += 16;
                if (k > 63) return No("damaged data");
                continue;
              }
              k += sym >> 4;
            }
            v = Extend(static_cast<uint32_t>(buf >> (64 - size)), size);
            take(size);
          }
          if (k > 63) return No("damaged data");
          const int d = v * q[k];
          sum += std::abs(d);
          c[kZig[k]] = static_cast<int16_t>(d);
          top = k++;
        }
        big = std::max(big, sum);
        *last++ = static_cast<uint8_t>(sum > kCalm ? top | kCheck : top);
      }
      if (p - (cnt >> 3) > end) return No("damaged data: the scan is too short");
    }
    if (big > kWild) return No("damaged data: impossible values");
    ready_.store(my + 1, std::memory_order_release);
  }
  if (rows_ < mh_) return leave.ok = true;                                     // the rest is not needed
  const int64_t used = static_cast<int64_t>(p - bits_.data()) * 8 - cnt;
  if (used > static_cast<int64_t>(nbits_) || static_cast<int64_t>(nbits_) - used >= 8) return No("damaged data: the scan has another length");
  leave.ok = true;
  return true;
}

bool FastJpeg::Pixels(uint8_t* bgra, size_t stride) {
  // One row of blocks after the other: 16 rows of brightness, 8 of each colour difference (kept with the last one of the row before), then the pixel rows
  // whose neighbours are there
  const int cw = W_ / 2;
  thread_local std::vector<uint8_t> yb, cb, cr;
  yb.resize(static_cast<size_t>(W_) * 17);                                     // line 0 = the last line of the row before
  cb.resize(static_cast<size_t>(cw) * 10); cr.resize(static_cast<size_t>(cw) * 10);      // lines 0, 1 = the last two of the row before
  uint8_t *Y = yb.data() + W_, *U = cb.data() + 2 * cw, *V = cr.data() + 2 * cw;
  bool sound = true;
  auto block = [&sound](const int16_t* co, int l, uint8_t* out, size_t st) {
    if (l & kCheck) {
      sound = IdctChecked(co, out, st) && sound;
    } else if (l == 0) {
      const int v = std::min(std::max(((co[0] * 4 + 16) >> 5) + 128, 0), 255);
      const uint64_t w = 0x0101010101010101ull * static_cast<uint64_t>(v);
      for (int i = 0; i < 8; ++i) std::memcpy(out + i * st, &w, 8);
    } else {
      Idct(co, out, st);
    }
  };
  for (int my = 0; my < rows_; ++my) {
    int r;
    for (int spin = 0; (r = ready_.load(std::memory_order_acquire)) <= my; ++spin) {
      if (r < 0) return false;
      if (spin > 2000) std::this_thread::yield();
    }
    for (const Run& s : dct_[my]) {
      for (int mx = s.from; mx < s.to; ++mx) {
        const size_t at = static_cast<size_t>(my) * mw_ + mx;
        const int16_t* c = &coef_[at * 6 * 64];
        const uint8_t* last = &last_[at * 6];
        if (need_[at] & kPixels) {
          uint8_t* y = Y + 16 * mx;
          block(c, last[0], y, W_);
          block(c + 64, last[1], y + 8, W_);
          block(c + 128, last[2], y + 8 * W_, W_);
          block(c + 192, last[3], y + 8 * W_ + 8, W_);
        }
        block(c + 256, last[4], U + 8 * mx, cw);
        block(c + 320, last[5], V + 8 * mx, cw);
      }
    }
    if (!sound) return false;
    auto pair = [&](int i, const uint8_t* y0, uint8_t* d0, const uint8_t* y1, uint8_t* d1, bool up, bool down) {   // the two pixel rows of colour row i
      for (const Run& s : draw_[i < 0 ? my - 1 : my]) {
        const int a = 8 * s.from, x = 2 * a;                                   // first colour value, first pixel
        const uint8_t* u[3] = {U + (up ? i - 1 : i) * cw + a, U + i * cw + a, U + (down ? i + 1 : i) * cw + a};
        const uint8_t* v[3] = {V + (up ? i - 1 : i) * cw + a, V + i * cw + a, V + (down ? i + 1 : i) * cw + a};
        Rows(y0 ? y0 + x : nullptr, y1 ? y1 + x : nullptr, u, v, 16 * (s.to - s.from), s.from > 0, s.to < mw_, d0 ? d0 + 4 * x : nullptr, d1 ? d1 + 4 * x : nullptr);
      }
    };
    uint8_t* D = bgra + static_cast<size_t>(my) * 16 * stride;
    if (my > 0) pair(-1, nullptr, nullptr, Y - W_, D - stride, true, true);     // the last pixel row of the row before
    for (int i = 0; i < 7; ++i) pair(i, Y + 2 * i * W_, D + 2 * i * stride, Y + (2 * i + 1) * W_, D + (2 * i + 1) * stride, my > 0 || i > 0, true);
    if (my + 1 < mh_) {
      pair(7, Y + 14 * W_, D + 14 * stride, nullptr, nullptr, true, false);
      std::memcpy(Y - W_, Y + 15 * W_, W_);
      std::memcpy(U - 2 * cw, U + 6 * cw, 2 * cw);
      std::memcpy(V - 2 * cw, V + 6 * cw, 2 * cw);
    } else {
      pair(7, Y + 14 * W_, D + 14 * stride, Y + 15 * W_, D + 15 * stride, true, false);
    }
  }
  // (a failure behind the last row, such as a scan that is too long, is Entropy()'s result)
  return true;
}

// ------------------------------------------------------------------------------------------------------------------- DCT --
// The "slow integer" inverse DCT of the JPEG library (jidctint.c), operation by operation. false: a step leaves the range in which all versions of the
// library agree.
bool FastJpeg::IdctChecked(const int16_t co[64], uint8_t* out, size_t st) {
  int32_t w[64];
  int32_t most = 0, far = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (int i = 0; i < 8; ++i) {
      int32_t x[8];
      for (int k = 0; k < 8; ++k) x[k] = pass == 0 ? co[8 * k + i] : w[8 * i + k];
      int32_t z1 = (x[2] + x[6]) * F0541;
      int32_t t2 = z1 - x[6] * F1847, t3 = z1 + x[2] * F0765;
      int32_t t0 = (x[0] + x[4]) * 8192, t1 = (x[0] - x[4]) * 8192;
      const int32_t a0 = t0 + t3, a3 = t0 - t3, a1 = t1 + t2, a2 = t1 - t2;
      t0 = x[7]; t1 = x[5]; t2 = x[3]; t3 = x[1];
      z1 = t0 + t3;
      int32_t z2 = t1 + t2, z3 = t0 + t2, z4 = t1 + t3;
      const int32_t z5 = (z3 + z4) * F1175;
      t0 *= F0298; t1 *= F2053; t2 *= F3072; t3 *= F1501;
      z1 *= -F0899; z2 *= -F2562; z3 = z3 * -F1961 + z5; z4 = z4 * -F0390 + z5;
      t0 += z1 + z3; t1 += z2 + z4; t2 += z2 + z3; t3 += z1 + z4;
      const int32_t y[8] = {a0 + t3, a1 + t2, a2 + t1, a3 + t0, a3 - t0, a2 - t1, a1 - t2, a0 - t3};
      for (int k = 0; k < 8; ++k) {
        if (pass == 0) {
          w[8 * k + i] = (y[k] + (1 << 10)) >> 11;
          most = std::max(most, std::abs(w[8 * k + i]));
        } else {
          const int32_t v = (y[k] + (1 << 17)) >> 18;
          far = std::max(far, std::abs(v));
          out[i * st + k] = static_cast<uint8_t>(std::min(std::max(v + 128, 0), 255));
        }
      }
    }
  }
  return most <= 16383 && far < 512;
}

#if defined(__aarch64__)
namespace {
const int16_t kDct[12] = {F0541 + F0765, F0541, F0541 - F1847, F1175, F1175 - F1961, F1175 - F0390, F0298 - F0899, -F0899, F1501 - F0899, F2053 - F2562, -F2562, F3072 - F2562};

// one direction of the DCT on four lines: e = the even part's a0 .. a3, o = the odd part; output k = e[k] + o[k], output 7 - k = e[k] - o[k]
inline __attribute__((always_inline)) void Half(int16x4_t x0, int16x4_t x1, int16x4_t x2, int16x4_t x3, int16x4_t x4, int16x4_t x5, int16x4_t x6, int16x4_t x7,
                                                int16x8_t A, int16x4_t B, int32x4_t e[4], int32x4_t o[4]) {
  const int32x4_t t3 = vmlal_laneq_s16(vmull_laneq_s16(x2, A, 0), x6, A, 1), t2 = vmlal_laneq_s16(vmull_laneq_s16(x2, A, 1), x6, A, 2);
  const int32x4_t t0 = vshll_n_s16(vadd_s16(x0, x4), 13), t1 = vshll_n_s16(vsub_s16(x0, x4), 13);
  e[0] = vaddq_s32(t0, t3); e[3] = vsubq_s32(t0, t3); e[1] = vaddq_s32(t1, t2); e[2] = vsubq_s32(t1, t2);
  const int16x4_t z3 = vadd_s16(x7, x3), z4 = vadd_s16(x5, x1);
  const int32x4_t a = vmlal_laneq_s16(vmull_laneq_s16(z3, A, 4), z4, A, 3), b = vmlal_laneq_s16(vmull_laneq_s16(z3, A, 3), z4, A, 5);
  o[3] = vmlal_laneq_s16(vmlal_laneq_s16(a, x7, A, 6), x1, A, 7);              // (x7: the library's tmp0, ... x1: tmp3)
  o[0] = vmlal_lane_s16(vmlal_laneq_s16(b, x7, A, 7), x1, B, 0);
  o[2] = vmlal_lane_s16(vmlal_lane_s16(b, x5, B, 1), x3, B, 2);
  o[1] = vmlal_lane_s16(vmlal_lane_s16(a, x5, B, 2), x3, B, 3);
}
inline __attribute__((always_inline)) void Zip8(int16x8_t r[8]) {              // rows <-> columns
  int16x8_t a[8], b[8];
  for (int i = 0; i < 4; ++i) { a[2 * i] = vzip1q_s16(r[i], r[i + 4]); a[2 * i + 1] = vzip2q_s16(r[i], r[i + 4]); }
  for (int i = 0; i < 4; ++i) { b[2 * i] = vzip1q_s16(a[i], a[i + 4]); b[2 * i + 1] = vzip2q_s16(a[i], a[i + 4]); }
  for (int i = 0; i < 4; ++i) { r[2 * i] = vzip1q_s16(b[i], b[i + 4]); r[2 * i + 1] = vzip2q_s16(b[i], b[i + 4]); }
}
}  // namespace

void FastJpeg::Idct(const int16_t co[64], uint8_t* out, size_t st) {
  const int16x8_t A = vld1q_s16(kDct);
  const int16x4_t B = vld1_s16(kDct + 8);
  int16x8_t r[8];
  int32x4_t e[4], o[4], E[4], Q[4];
  for (int i = 0; i < 8; ++i) r[i] = vld1q_s16(co + 8 * i);
  Half(vget_low_s16(r[0]), vget_low_s16(r[1]), vget_low_s16(r[2]), vget_low_s16(r[3]), vget_low_s16(r[4]), vget_low_s16(r[5]), vget_low_s16(r[6]), vget_low_s16(r[7]), A, B, e, o);
  Half(vget_high_s16(r[0]), vget_high_s16(r[1]), vget_high_s16(r[2]), vget_high_s16(r[3]), vget_high_s16(r[4]), vget_high_s16(r[5]), vget_high_s16(r[6]), vget_high_s16(r[7]), A, B, E, Q);
  for (int i = 0; i < 4; ++i) {
    r[i] = vrshrn_high_n_s32(vrshrn_n_s32(vaddq_s32(e[i], o[i]), 11), vaddq_s32(E[i], Q[i]), 11);
    r[7 - i] = vrshrn_high_n_s32(vrshrn_n_s32(vsubq_s32(e[i], o[i]), 11), vsubq_s32(E[i], Q[i]), 11);
  }
  Zip8(r);
  Half(vget_low_s16(r[0]), vget_low_s16(r[1]), vget_low_s16(r[2]), vget_low_s16(r[3]), vget_low_s16(r[4]), vget_low_s16(r[5]), vget_low_s16(r[6]), vget_low_s16(r[7]), A, B, e, o);
  Half(vget_high_s16(r[0]), vget_high_s16(r[1]), vget_high_s16(r[2]), vget_high_s16(r[3]), vget_high_s16(r[4]), vget_high_s16(r[5]), vget_high_s16(r[6]), vget_high_s16(r[7]), A, B, E, Q);
  for (int i = 0; i < 4; ++i) {                                                // the rounding shift by 18 in two steps: the upper 16 bits, then 2 with rounding
    r[i] = vaddhn_high_s32(vaddhn_s32(e[i], o[i]), E[i], Q[i]);
    r[7 - i] = vsubhn_high_s32(vsubhn_s32(e[i], o[i]), E[i], Q[i]);
  }
  int8x16_t q[4], t[4];
  for (int i = 0; i < 4; ++i) q[i] = vqrshrn_high_n_s16(vqrshrn_n_s16(r[2 * i], 2), r[2 * i + 1], 2);
  for (int n = 0; n < 3; ++n) {                                                // columns -> rows
    t[0] = vzip1q_s8(q[0], q[2]); t[1] = vzip2q_s8(q[0], q[2]); t[2] = vzip1q_s8(q[1], q[3]); t[3] = vzip2q_s8(q[1], q[3]);
    q[0] = t[0]; q[1] = t[1]; q[2] = t[2]; q[3] = t[3];
  }
  for (int i = 0; i < 4; ++i) {
    const uint8x16_t v = veorq_u8(vreinterpretq_u8_s8(q[i]), vdupq_n_u8(128));
    vst1_u8(out + 2 * i * st, vget_low_u8(v));
    vst1_u8(out + (2 * i + 1) * st, vget_high_u8(v));
  }
}
#elif CV_SIMD128
namespace {
using cv::v_int16x8;
using cv::v_int32x4;
using cv::v_uint8x16;

inline v_int16x8 Two(int a, int b) {
  const short x = static_cast<short>(a), y = static_cast<short>(b);
  return v_int16x8(x, y, x, y, x, y, x, y);
}

// one direction of the DCT on eight lines at once; the results have 13 more fraction bits: s[0..7] = low halves of the outputs, h[0..7] = high halves
inline void Pass(const v_int16x8 r[8], v_int32x4 lo[8], v_int32x4 hi[8]) {
  v_int16x8 a, b;
  // even part
  cv::v_zip(r[2], r[6], a, b);
  const v_int16x8 e3 = Two(F0541 + F0765, F0541), e2 = Two(F0541, F0541 - F1847);
  const v_int32x4 t3l = cv::v_dotprod(a, e3), t3h = cv::v_dotprod(b, e3), t2l = cv::v_dotprod(a, e2), t2h = cv::v_dotprod(b, e2);
  cv::v_zip(r[0], r[4], a, b);
  const v_int16x8 pp = Two(8192, 8192), pm = Two(8192, -8192);
  const v_int32x4 t0l = cv::v_dotprod(a, pp), t0h = cv::v_dotprod(b, pp), t1l = cv::v_dotprod(a, pm), t1h = cv::v_dotprod(b, pm);
  const v_int32x4 a0l = t0l + t3l, a0h = t0h + t3h, a3l = t0l - t3l, a3h = t0h - t3h, a1l = t1l + t2l, a1h = t1h + t2h, a2l = t1l - t2l, a2h = t1h - t2h;
  // odd part: x7, x5, x3, x1
  v_int16x8 c, d;
  cv::v_zip(r[7], r[1], a, b);                                                 // t0, t3
  cv::v_zip(r[5], r[3], c, d);                                                 // t1, t2
  v_int16x8 zl, zh;
  cv::v_zip(cv::v_add_wrap(r[7], r[3]), cv::v_add_wrap(r[5], r[1]), zl, zh);   // z3, z4
  const v_int16x8 k3 = Two(F1175 - F1961, F1175), k4 = Two(F1175, F1175 - F0390);
  const v_int32x4 z3l = cv::v_dotprod(zl, k3), z3h = cv::v_dotprod(zh, k3), z4l = cv::v_dotprod(zl, k4), z4h = cv::v_dotprod(zh, k4);
  const v_int16x8 k0 = Two(F0298 - F0899, -F0899), k33 = Two(-F0899, F1501 - F0899), k1 = Two(F2053 - F2562, -F2562), k2 = Two(-F2562, F3072 - F2562);
  const v_int32x4 o0l = cv::v_dotprod(a, k0) + z3l, o0h = cv::v_dotprod(b, k0) + z3h, o3l = cv::v_dotprod(a, k33) + z4l, o3h = cv::v_dotprod(b, k33) + z4h;
  const v_int32x4 o1l = cv::v_dotprod(c, k1) + z4l, o1h = cv::v_dotprod(d, k1) + z4h, o2l = cv::v_dotprod(c, k2) + z3l, o2h = cv::v_dotprod(d, k2) + z3h;
  lo[0] = a0l + o3l; hi[0] = a0h + o3h; lo[7] = a0l - o3l; hi[7] = a0h - o3h;
  lo[1] = a1l + o2l; hi[1] = a1h + o2h; lo[6] = a1l - o2l; hi[6] = a1h - o2h;
  lo[2] = a2l + o1l; hi[2] = a2h + o1h; lo[5] = a2l - o1l; hi[5] = a2h - o1h;
  lo[3] = a3l + o0l; hi[3] = a3h + o0h; lo[4] = a3l - o0l; hi[4] = a3h - o0h;
}

inline void Transpose(v_int16x8 r[8]) {
  v_int16x8 a[8], b[8];
  for (int i = 0; i < 4; ++i) cv::v_zip(r[i], r[i + 4], a[2 * i], a[2 * i + 1]);
  for (int i = 0; i < 4; ++i) cv::v_zip(a[i], a[i + 4], b[2 * i], b[2 * i + 1]);
  for (int i = 0; i < 4; ++i) cv::v_zip(b[i], b[i + 4], r[2 * i], r[2 * i + 1]);
}
}  // namespace

void FastJpeg::Idct(const int16_t co[64], uint8_t* out, size_t st) {
  v_int16x8 r[8];
  v_int32x4 lo[8], hi[8];
  for (int i = 0; i < 8; ++i) r[i] = cv::v_load(co + 8 * i);
  Pass(r, lo, hi);
  for (int i = 0; i < 8; ++i) r[i] = cv::v_rshr_pack<11>(lo[i], hi[i]);
  Transpose(r);
  Pass(r, lo, hi);
  for (int i = 0; i < 8; ++i) r[i] = cv::v_pack(cv::v_shr<16>(lo[i]), cv::v_shr<16>(hi[i]));       // the rounding shift by 18 in two steps: 16, then 2 with rounding
  Transpose(r);
  const v_uint8x16 centre = cv::v_setall_u8(128);
  for (int i = 0; i < 8; i += 2) {
    const v_uint8x16 v = cv::v_reinterpret_as_u8(cv::v_rshr_pack<2>(r[i], r[i + 1])) ^ centre;
    cv::v_store_low(out + i * st, v);
    cv::v_store_high(out + (i + 1) * st, v);
  }
}
#else
void FastJpeg::Idct(const int16_t co[64], uint8_t* out, size_t st) { IdctChecked(co, out, st); }
#endif

// ---------------------------------------------------------------------------------------------------------------- colours --
// Two pixel rows from their brightness (y0, y1; a null row is not made) and the colour differences of the rows above, at and below (cb[0..2]): the
// library's smooth interpolation ((3 near + far) in both directions, rounded alternately) and its fixed-point colour conversion. left, right: there are colour
// values before the first and behind the last one (else, at the picture's edges, these are repeated). W: a multiple of 16.
void FastJpeg::RowsPlain(const uint8_t* y0, const uint8_t* y1, const uint8_t* const cb[3], const uint8_t* const cr[3], int W, bool left, bool right, uint8_t* d0, uint8_t* d1) {
  const int first = left ? -1 : 0, end = W / 2 - (right ? 0 : 1);
  auto fine = [&](const uint8_t* near, const uint8_t* far, int x) {
    const int i = x >> 1, j = (x & 1) ? std::min(i + 1, end) : std::max(i - 1, first);
    return ((3 * near[i] + far[i]) * 3 + 3 * near[j] + far[j] + ((x & 1) ? 7 : 8)) >> 4;
  };
  for (int r = 0; r < 2; ++r) {
    const uint8_t* y = r ? y1 : y0;
    uint8_t* d = r ? d1 : d0;
    if (!d) continue;
    for (int x = 0; x < W; ++x) {
      const int u = fine(cb[1], cb[r ? 2 : 0], x) - 128, v = fine(cr[1], cr[r ? 2 : 0], x) - 128;
      const int B = y[x] + ((116130 * u + 32768) >> 16), G = y[x] + ((-22554 * u - 46802 * v + 32768) >> 16), R = y[x] + ((91881 * v + 32768) >> 16);
      d[4 * x] = static_cast<uint8_t>(std::min(std::max(B, 0), 255));
      d[4 * x + 1] = static_cast<uint8_t>(std::min(std::max(G, 0), 255));
      d[4 * x + 2] = static_cast<uint8_t>(std::min(std::max(R, 0), 255));
      d[4 * x + 3] = 255;
    }
  }
}

#if defined(__aarch64__)
namespace {
// the rounding high multiplication gives the library's rounded products for all 256 values
constexpr int Rdm(int a, int c) { return (2 * a * c + 32768) >> 16; }
constexpr bool Same(int from, int to) { return from == to || (Rdm(2 * from, 22971) == ((91881 * from + 32768) >> 16) && Rdm(2 * from, 29033) == ((116130 * from + 32768) >> 16) && Same(from + 1, to)); }
static_assert(Same(-128, 128), "a colour constant does not give the library's rounding");
}  // namespace
void FastJpeg::Rows(const uint8_t* y0, const uint8_t* y1, const uint8_t* const cb[3], const uint8_t* const cr[3], int W, bool left, bool right, uint8_t* d0, uint8_t* d1) {
  const int cw = W / 2;                                                        // a multiple of 8
  const int16x4_t K = {22971, 29033, -11277, -23401};
  const int16x8_t even = vdupq_n_s16(8 - 2048), odd = vdupq_n_s16(7 - 2048);   // rounding, and 128 less behind the shift by 4
  const uint8x8_t three = vdup_n_u8(3);
  auto sum = [&](const uint8_t* n, const uint8_t* f) { return vreinterpretq_s16_u16(vmlal_u8(vmovl_u8(vld1_u8(f)), vld1_u8(n), three)); };   // 3 near + far of 8 colour values
  for (int r = 0; r < 2; ++r) {
    const uint8_t* y = r ? y1 : y0;
    uint8_t* d = r ? d1 : d0;
    if (!d) continue;
    const uint8_t *un = cb[1], *uf = cb[r ? 2 : 0], *vn = cr[1], *vf = cr[r ? 2 : 0];
    int16x8_t u = sum(un, uf), v = sum(vn, vf);
    int16x8_t ul = left ? sum(un - 8, uf - 8) : vdupq_laneq_s16(u, 0), vl = left ? sum(vn - 8, vf - 8) : vdupq_laneq_s16(v, 0);
    for (int x = 0; x < cw; x += 8) {
      const bool end = x + 8 >= cw && !right;
      const int16x8_t ur = end ? vdupq_laneq_s16(u, 7) : sum(un + x + 8, uf + x + 8), vr = end ? vdupq_laneq_s16(v, 7) : sum(vn + x + 8, vf + x + 8);
      const int16x8_t u3 = vaddq_s16(u, vshlq_n_s16(u, 1)), v3 = vaddq_s16(v, vshlq_n_s16(v, 1));
      const int16x8_t ue = vshrq_n_s16(vaddq_s16(vaddq_s16(u3, even), vextq_s16(ul, u, 7)), 4), uo = vshrq_n_s16(vaddq_s16(vaddq_s16(u3, odd), vextq_s16(u, ur, 1)), 4);
      const int16x8_t ve = vshrq_n_s16(vaddq_s16(vaddq_s16(v3, even), vextq_s16(vl, v, 7)), 4), vo = vshrq_n_s16(vaddq_s16(vaddq_s16(v3, odd), vextq_s16(v, vr, 1)), 4);
      const uint8x16_t yy = vld1q_u8(y + 2 * x);
      uint8x16x4_t p;
      const int16x8_t a[2] = {vzip1q_s16(ue, uo), vzip2q_s16(ue, uo)}, b[2] = {vzip1q_s16(ve, vo), vzip2q_s16(ve, vo)};
      uint8x8_t B[2], G[2], R[2];
      for (int h = 0; h < 2; ++h) {
        const uint8x8_t yh = h ? vget_high_u8(yy) : vget_low_u8(yy);
        const int16x8_t rr = vqrdmulhq_lane_s16(vshlq_n_s16(b[h], 1), K, 0), bb = vqrdmulhq_lane_s16(vshlq_n_s16(a[h], 1), K, 1);
        const int32x4_t gl = vmlal_lane_s16(vmull_lane_s16(vget_low_s16(a[h]), K, 2), vget_low_s16(b[h]), K, 3), gh = vmlal_high_lane_s16(vmull_high_lane_s16(a[h], K, 2), b[h], K, 3);
        const int16x8_t gg = vrshrn_high_n_s32(vrshrn_n_s32(gl, 15), gh, 15);
        R[h] = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(vreinterpretq_u16_s16(rr), yh)));
        G[h] = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(vreinterpretq_u16_s16(gg), yh)));
        B[h] = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(vreinterpretq_u16_s16(bb), yh)));
      }
      p.val[0] = vcombine_u8(B[0], B[1]); p.val[1] = vcombine_u8(G[0], G[1]); p.val[2] = vcombine_u8(R[0], R[1]); p.val[3] = vdupq_n_u8(255);
      vst4q_u8(d + 8 * x, p);
      ul = u; vl = v; u = ur; v = vr;
    }
  }
}
#elif CV_SIMD128
void FastJpeg::Rows(const uint8_t* y0, const uint8_t* y1, const uint8_t* const cb[3], const uint8_t* const cr[3], int W, bool left, bool right, uint8_t* d0, uint8_t* d1) {
  using namespace cv;
  const int cw = W / 2;
  thread_local std::vector<int16_t> sums;
  sums.resize(static_cast<size_t>(cw + 16) * 2);
  int16_t *su = sums.data() + 1, *sv = su + cw + 16;                           // 3 near + far of a colour row, one more value at both ends
  const v_uint8x16 full = v_setall_u8(255);
  const v_int16x8 half7 = v_setall_s16(7), half8 = v_setall_s16(8), c128 = v_setall_s16(128);
  const v_int16x8 kb = Two(116130 - 131072, 16384), kr = Two(91881 - 65536, 16384), kg = Two(-22554, 65536 - 46802);      // (16384 x 2 = the rounding half)
  const v_int16x8 two = v_setall_s16(2);
  const v_int32x4 half = v_setall_s32(32768);
  for (int r = 0; r < 2; ++r) {
    const uint8_t* y = r ? y1 : y0;
    uint8_t* d = r ? d1 : d0;
    if (!d) continue;
    for (int p = 0; p < 2; ++p) {
      const uint8_t *n = (p ? cr : cb)[1], *f = (p ? cr : cb)[r ? 2 : 0];
      int16_t* s = p ? sv : su;
      for (int x = 0; x < cw; x += 8) {
        const v_uint16x8 near = v_load_expand(n + x), far = v_load_expand(f + x);
        v_store(s + x, v_reinterpret_as_s16(near + near + near + far));
      }
      s[-1] = left ? static_cast<int16_t>(3 * n[-1] + f[-1]) : s[0];
      s[cw] = right ? static_cast<int16_t>(3 * n[cw] + f[cw]) : s[cw - 1];
    }
    for (int x = 0; x < cw; x += 8) {                                          // 16 pixels
      v_int16x8 uv[2][2];
      for (int p = 0; p < 2; ++p) {
        const int16_t* s = (p ? sv : su) + x;
        const v_int16x8 m = v_load(s), m3 = m + m + m, even = v_shr<4>(m3 + v_load(s - 1) + half8) - c128, odd = v_shr<4>(m3 + v_load(s + 1) + half7) - c128;
        v_zip(even, odd, uv[p][0], uv[p][1]);
      }
      v_uint16x8 yy[2];
      v_expand(v_load(y + 2 * x), yy[0], yy[1]);
      v_int16x8 B[2], G[2], R[2];
      for (int h = 0; h < 2; ++h) {
        const v_int16x8 u = uv[0][h], v = uv[1][h], yh = v_reinterpret_as_s16(yy[h]);
        v_int16x8 a, b;
        v_zip(u, two, a, b);
        B[h] = yh + u + u + v_pack(v_shr<16>(v_dotprod(a, kb)), v_shr<16>(v_dotprod(b, kb)));
        v_zip(v, two, a, b);
        R[h] = yh + v + v_pack(v_shr<16>(v_dotprod(a, kr)), v_shr<16>(v_dotprod(b, kr)));
        v_zip(u, v, a, b);
        G[h] = yh - v + v_pack(v_shr<16>(v_dotprod(a, kg) + half), v_shr<16>(v_dotprod(b, kg) + half));
      }
      v_store_interleave(d + 8 * x, v_pack_u(B[0], B[1]), v_pack_u(G[0], G[1]), v_pack_u(R[0], R[1]), full);
    }
  }
}
#else
void FastJpeg::Rows(const uint8_t* y0, const uint8_t* y1, const uint8_t* const cb[3], const uint8_t* const cr[3], int W, bool left, bool right, uint8_t* d0, uint8_t* d1) {
  RowsPlain(y0, y1, cb, cr, W, left, right, d0, d1);
}
#endif

}  // namespace depth_estimation
