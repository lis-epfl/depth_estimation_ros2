// Small instructions around the 8-bit products of tail_products.h: constants from shared memory, integer multiply-add, sums read as floats
#pragma once
#include "tail_products.h"

namespace sa {

constexpr float MAGF = 12582912.f;      // 1.5 * 2^23: int32 sums are started there and read as floats
struct K4 { float a0, a1, b0, b1; };
DFI K4 ldk4(uint32_t a) { K4 r; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.a0), "=f"(r.a1), "=f"(r.b0), "=f"(r.b1) : "r"(a)); return r; }
DFI float2 ldk2(uint32_t a) { float2 r; asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "r"(a)); return r; }
template <int SH> DFI uint32_t madu(uint32_t a, uint32_t c) { uint32_t r; asm("mad.lo.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(1 << SH), "r"(c)); return r; }                // c + (a << SH)
DFI uint32_t fbits(float x) { return __float_as_uint(x); }

}  // namespace sa
