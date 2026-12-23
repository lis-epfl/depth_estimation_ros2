// Small instructions and conversions of attention_fuse8.h
#pragma once
#include "attention_device.h"
namespace sf {
DFI float fsat(float a, float b, float c) { float r; asm("fma.rn.ftz.sat.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
DFI float tanh_(float x) { float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DFI u32 hfma(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.ftz.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DFI u32 hsub(u32 a, u32 b) { u32 r; asm("sub.rn.ftz.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DFI u32 hmul(u32 a, u32 b) { u32 r; asm("mul.rn.ftz.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
template <int SEL> DFI u32 prmt(u32 a, u32 b) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(SEL)); return r; }
DFI float asf(u32 x) { return *reinterpret_cast<const float*>(&x); }
DFI u32 asu(float x) { return *reinterpret_cast<const u32*>(&x); }
}  // namespace sf
