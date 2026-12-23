// A decoder for the cameras' JPEG pictures (baseline, 4:2:0, 8 bit, one scan, no restart marks): bit for bit the picture that OpenCV's imdecode
// (libjpeg-turbo: exact integer DCT, smooth chroma) gives, as BGRA straight into the buffer the GPU reads, in a fraction of the time, and one picture
// can be worked on by two threads. Everything else (another form, another size, any damage) is left to OpenCV: Decode() says so and the caller decodes the
// picture as before.
#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace depth_estimation {

class FastJpeg {
 public:
  // From now on only a part of W x H pictures is made: blocks[y * (W / 16) + x] != 0 for every block of 16 x 16 pixels that is needed. These have OpenCV's
  // pixels, the others keep what the buffer had before. The rows below the last needed one are not even looked at: damage there is not noticed (it does no harm).
  void Only(int W, int H, const std::vector<uint8_t>& blocks);

  // Runs a job in another thread, now or later (Workers::Run)
  using Helper = std::function<void(std::function<void()>)>;
  // One picture. false: not a picture of this form, or a damaged one (why() says which); then the pixels are not to be used.
  // helper (optional): the pixels are made in its thread while the rest of the coefficients is still being read. If it does not begin in time, this
  // thread does that part as well, so no thread ever waits for a job that has not begun.
  bool Decode(const uint8_t* data, size_t bytes, int W, int H, uint8_t* bgra, size_t stride, const Helper& helper = nullptr);

  // The parts of Decode(): Begin(), then Entropy() in one thread and Pixels() in the same or another one (it follows the entropy decoder row by row);
  // the picture is good when all three returned true.
  bool Begin(const uint8_t* data, size_t bytes, int W, int H);
  bool Entropy();
  bool Pixels(uint8_t* bgra, size_t stride);
  const char* why() const { return why_; }

  // for tests: the two inner steps against a plain version
  static void Idct(const int16_t coef[64], uint8_t* out, size_t stride);
  static bool IdctChecked(const int16_t coef[64], uint8_t* out, size_t stride);
  static void Rows(const uint8_t* y0, const uint8_t* y1, const uint8_t* const cb[3], const uint8_t* const cr[3], int W, bool left, bool right, uint8_t* d0, uint8_t* d1);
  static void RowsPlain(const uint8_t* y0, const uint8_t* y1, const uint8_t* const cb[3], const uint8_t* const cr[3], int W, bool left, bool right, uint8_t* d0, uint8_t* d1);

 private:
  static constexpr int kLook = 11;
  struct Table {
    std::array<uint8_t, 16> count{};           // the table as the file gives it
    std::array<uint8_t, 256> value{};
    int values = 0;
    bool known = false;
    std::array<uint32_t, 1 << kLook> look{};   // next bits -> code (and extra bits, where they fit): see Build
    int32_t maxcode[18];                       // longest first bits of every length, left-aligned to 16 bits
    int32_t delta[17];
    bool Build(bool dc);
  };
  struct Run { int from, to; };                 // neighbouring blocks of one row, `to` not included
  bool No(const char* why) { why_ = why; return false; }
  bool Header(const uint8_t* d, size_t n, int W, int H, size_t* scan);

  Table dc_[4], ac_[4];
  uint16_t quant_[4][64];                       // in the file's (zigzag) order
  bool have_quant_[4] = {false, false, false, false};
  int tq_[3], td_[3], ta_[3];
  int W_ = 0, H_ = 0, mw_ = 0, mh_ = 0;         // pixels, blocks of 16 x 16 pixels
  int need_w_ = 0, need_h_ = 0, rows_ = 0;      // the size that the next three are for; the rows of blocks to be read
  std::vector<uint8_t> need_;                   // [mh][mw] kPixels: this block's pixels are wanted; kColour: a neighbour's are, for which its colours are needed
  std::vector<std::vector<Run>> draw_, dct_;    // [mh] the blocks with kPixels, the ones with any of the two
  std::vector<uint8_t> bits_;                   // the scan without its stuffed zero bytes
  size_t nbits_ = 0;
  std::vector<int16_t> coef_;                   // [mh][mw][6][64], multiplied by the quantisation
  std::vector<uint8_t> last_;                   // [mh][mw][6] last coefficient that is not zero
  std::atomic<int> ready_{0};                   // rows of blocks whose coefficients are there (-1: damaged)
  const char* why_ = "";
};

}  // namespace depth_estimation
