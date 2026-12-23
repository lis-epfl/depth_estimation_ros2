// TensorRT plugins "SphMatch2" and "SphLook" (IPluginV3) around the kernels of sph_match2.h. Registered by static constructors:
// LD_PRELOAD=<this library> (trtexec, depth_offline, the ROS node) or ctypes.CDLL(<this library>, RTLD_GLOBAL) (Python) is enough.
//   SphMatch2   input ftr4 [2B,64,H,W] (B left views, then B right)
//     mode 0: disp0, conf0, occ0 [B,1,H,W], corr1, corr2 [B,9,H,W], disp2, mass2 [B,1,H,W], ex [B,23,H,W]
//     mode 1: disp0, conf0, occ0, disp2, mass2 [B,1,H,W], joint [B,64,H,W] = [local_inputs (41), ex (23)]
//     attributes: gamma, beta (64 floats each: the layer norm), eps, iters, mode, literal, corr_scale
//   SphLook     inputs ftr4, d1 [B,1,H,W], disp0 [B,1,H,W]; output re [B,36,H,W];  attributes: gamma, beta, eps
//               joint form: three more inputs ex [B,23,H,W] (of SphMatch2), l0, l1 [B,1,H,W]; output [B,61,H,W] = [re, ex, tanh(l0 / 3), tanh(l1 / 3)]
// ex, joint and re are INT8 (C/32, with the scale the builder assigns to the tensor: 1 / 127 for the range [-1, 1]) or FP16.
// enqueue() launches kernels and nothing else (no copy, no allocation, no synchronisation): it can be captured in a CUDA graph.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>
#include "../ops_version.h"
#include "sph_match2.h"

namespace sphm2 {
using namespace nvinfer1;

struct Params { float gamma[64], beta[64]; float eps, corr_scale; int iters, mode, literal; bool loaded; };       // loaded: out of an engine file, not while one is built

static bool half_map(const DynamicPluginTensorDesc& t) { return t.desc.type == DataType::kHALF && t.desc.format == TensorFormat::kLINEAR; }
static bool features(const DynamicPluginTensorDesc& t) {
  return (t.desc.type == DataType::kINT8 && t.desc.format == TensorFormat::kCHW32) || (t.desc.type == DataType::kHALF && (t.desc.format == TensorFormat::kLINEAR || t.desc.format == TensorFormat::kCHW16));
}
static int fmt(TensorFormat f) { return f == TensorFormat::kLINEAR ? SPH_LINEAR : f == TensorFormat::kCHW16 || f == TensorFormat::kHWC8 ? SPH_CHW16 : f == TensorFormat::kCHW32 ? SPH_CHW32 : -1; }      // HWC8 only for 9 .. 16 channels: the same bytes as C/16
static int typ(DataType t) { return t == DataType::kINT8 ? SPH_INT8 : SPH_HALF; }
static void norm(SphNorm& n, const Params& p, const PluginTensorDesc& in) { memcpy(n.gamma, p.gamma, sizeof(n.gamma)); memcpy(n.beta, p.beta, sizeof(n.beta)); n.eps = p.eps; n.in_scale = in.type == DataType::kINT8 ? in.scale : 1.f; }

template <class Self> class Base : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
 public:
  explicit Base(const Params& p) : p_(p) { init(); }
  Base(const Base& o) : IPluginV3(), IPluginV3OneCore(), IPluginV3OneBuild(), IPluginV3OneRuntime(), p_(o.p_) { init(); }
  IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
    switch (type) {
      case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
      case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
      case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
    }
    return nullptr;
  }
  IPluginV3* clone() noexcept override { return new (std::nothrow) Self(static_cast<const Self&>(*this)); }
  AsciiChar const* getPluginName() const noexcept override { return Self::name(); }
  AsciiChar const* getPluginVersion() const noexcept override { return DEPTH_OPS_VERSION; }
  AsciiChar const* getPluginNamespace() const noexcept override { return ""; }
  int32_t getOutputDataTypes(DataType* out, int32_t nbOut, const DataType* in, int32_t) const noexcept override {
    for (int i = 0; i < nbOut; i++) out[i] = in[0] == DataType::kINT8 ? DataType::kHALF : in[0];     // kFLOAT in weakly typed networks (TensorRT then picks the precision)
    return 0;
  }
  char const* getTimingCacheID() noexcept override { return id_.c_str(); }
  char const* getMetadataString() noexcept override { return id_.c_str(); }
  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { Self::prepare(0); return clone(); }      // module load + kernel attributes before any capture
  PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fc_; }
  int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbIn, PluginTensorDesc const*, int32_t) noexcept override {
    const Dims& d = in[0].dims; if (d.nbDims != 4 || d.d[1] != 64 || d.d[0] < 2 || d.d[0] % 2 || d.d[2] < 1) { fprintf(stderr, "%s: unsupported input shape\n", Self::name()); return -1; }
    for (int i = 1; i < nbIn; i++) {                                                                  // SphLook: the maps and the input channels of SphMatch2 belong to the same cells
      const Dims& m = in[i].dims; if (m.nbDims == 4 && m.d[0] == d.d[0] / 2 && m.d[1] == (i == 3 ? 23 : 1) && m.d[2] == d.d[2] && m.d[3] == d.d[3]) continue;
      fprintf(stderr, "%s: input %d does not fit the first one\n", Self::name(), i); return -1;
    }
    if (d.d[3] < 80) {                                                                                // features that are not finite make the kernel look up column 255: outside its shared memory at 64 and 72 cells
      fprintf(stderr, "%s: width %d not supported\n", Self::name(), (int)d.d[3]); return -1;
    }
    const int rc = Self::prepare((int)d.d[3]); if (rc) fprintf(stderr, "%s: width %d not supported or CUDA error (%d)\n", Self::name(), (int)d.d[3], rc);
    return rc;
  }

 protected:
  Params p_;
  // An engine that was loaded must know the step of every INT8 tensor; while one is built TensorRT runs the kernels for their time only.
  bool scales(PluginTensorDesc const* in, int nbIn, PluginTensorDesc const* out, int nbOut) const {
    for (int i = 0; p_.loaded && i < nbIn + nbOut; i++) {
      const PluginTensorDesc& d = i < nbIn ? in[i] : out[i - nbIn]; if (d.type != DataType::kINT8 || (d.scale > 0.f && d.scale < 1e30f)) continue;
      fprintf(stderr, "%s: tensor %d has no valid INT8 scale\n", Self::name(), i); return false;
    }
    return true;
  }
  int32_t shapes(DimsExprs const* in, DimsExprs* out, int32_t nbOut, IExprBuilder& eb, const int* ch) {
    if (in[0].nbDims != 4) return -1;
    for (int i = 0; i < nbOut; i++) {
      out[i].nbDims = 4; out[i].d[0] = eb.operation(DimensionOperation::kFLOOR_DIV, *in[0].d[0], *eb.constant(2)); out[i].d[1] = eb.constant(ch[i]); out[i].d[2] = in[0].d[2]; out[i].d[3] = in[0].d[3];
    }
    return 0;
  }

 private:
  void init() {
    fields_ = {{"gamma", p_.gamma, PluginFieldType::kFLOAT32, 64}, {"beta", p_.beta, PluginFieldType::kFLOAT32, 64}, {"eps", &p_.eps, PluginFieldType::kFLOAT32, 1}, {"corr_scale", &p_.corr_scale, PluginFieldType::kFLOAT32, 1},
               {"iters", &p_.iters, PluginFieldType::kINT32, 1}, {"mode", &p_.mode, PluginFieldType::kINT32, 1}, {"literal", &p_.literal, PluginFieldType::kINT32, 1}};
    fields_.resize(Self::kFields); fc_.nbFields = (int32_t)fields_.size(); fc_.fields = fields_.data(); id_ = std::string(Self::name()) + "_" DEPTH_OPS_VERSION "_i" + std::to_string(p_.iters) + "_m" + std::to_string(p_.mode);
  }
  std::vector<PluginField> fields_; PluginFieldCollection fc_{}; std::string id_;
};

class Match2 final : public Base<Match2> {
 public:
  using Base::Base;
  static constexpr int kFields = 7;                                                                   // gamma, beta, eps, corr_scale, iters, mode, literal
  static const char* name() { return "SphMatch2"; }
  static int prepare(int W) { return sph_match2_prepare(W); }
  int nout() const { return p_.mode ? 6 : 8; }
  int32_t getNbOutputs() const noexcept override { return nout(); }
  int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t nbIn, DynamicPluginTensorDesc const*, int32_t nbOut) noexcept override { return nbIn == 1 && nbOut == nout() ? 0 : -1; }
  bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t nbIn, int32_t) noexcept override {
    if (pos < nbIn) return features(io[pos]);
    const int o = pos - nbIn; const auto& d = io[pos].desc;
    if (o == nout() - 1) return features(io[pos]);                                                    // ex / joint: INT8 C/32, FP16 linear or C/16
    if (!p_.mode && (o == 3 || o == 4)) return d.type == DataType::kHALF && (o == 3 ? d.format == TensorFormat::kLINEAR || d.format == TensorFormat::kCHW16 || d.format == TensorFormat::kHWC8 : d.format == io[pos - 1].desc.format);
    return half_map(io[pos]);
  }
  int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t nbOut, IExprBuilder& eb) noexcept override {
    static const int c0[8] = {1, 1, 1, 9, 9, 1, 1, 23}, c1[6] = {1, 1, 1, 1, 1, 64}; return shapes(in, out, nbOut, eb, p_.mode ? c1 : c0);
  }
  size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
    const Dims& d = in[0].max; return p_.mode ? (size_t)(d.d[0] / 2) * d.d[2] * d.d[3] * 4 : 0;
  }
  int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* i, void* const* o, void* work, cudaStream_t s) noexcept override {
    if (!scales(in, 1, out, nout())) return -1;
    SphMatch2Args a; memset(&a, 0, sizeof(a)); a.in = i[0]; a.disp0 = o[0]; a.conf0 = o[1]; a.occ0 = o[2]; const int e = nout() - 1;
    if (p_.mode) { a.disp2 = o[3]; a.mass2 = o[4]; a.work = (float*)work; } else { a.corr1 = o[3]; a.corr2 = o[4]; a.disp2 = o[5]; a.mass2 = o[6]; a.corr_format = fmt(out[3].format); }
    a.ex = o[e]; a.ex_type = typ(out[e].type); a.ex_format = fmt(out[e].format); a.ex_scale = out[e].type == DataType::kINT8 ? out[e].scale : 1.f; a.corr_scale = p_.corr_scale;
    a.B = (int)in[0].dims.d[0] / 2; a.H = (int)in[0].dims.d[2]; a.iters = p_.iters; a.mode = p_.mode; a.literal = p_.literal; norm(a.n, p_, in[0]);
    const int rc = sph_match2_launch(a, (int)in[0].dims.d[3], typ(in[0].type), fmt(in[0].format), s); if (rc) fprintf(stderr, "SphMatch2: launch failed (%d)\n", rc);
    return rc;
  }
};

class Look final : public Base<Look> {
 public:
  using Base::Base;
  static constexpr int kFields = 3;                                                                   // gamma, beta, eps
  static const char* name() { return "SphLook"; }
  static int prepare(int W) { return sph_look_prepare(W); }
  int32_t getNbOutputs() const noexcept override { return 1; }
  int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t nbIn, DynamicPluginTensorDesc const*, int32_t nbOut) noexcept override { return (nbIn == 3 || nbIn == 6) && nbOut == 1 ? 0 : -1; }
  bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t nbIn, int32_t) noexcept override {
    if (pos == 0 || (nbIn == 6 && pos == 3)) return features(io[pos]);
    if (pos < nbIn) return half_map(io[pos]);
    return features(io[pos]) && (nbIn == 3 || (io[pos].desc.type == io[3].desc.type && io[pos].desc.format == io[3].desc.format));                     // joint form: ex is copied, both in the same layout
  }
  int32_t getOutputShapes(DimsExprs const* in, int32_t nbIn, DimsExprs const*, int32_t, DimsExprs* out, int32_t nbOut, IExprBuilder& eb) noexcept override { const int c[1] = {nbIn == 6 ? 61 : 36}; return shapes(in, out, nbOut, eb, c); }
  int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* i, void* const* o, void*, cudaStream_t s) noexcept override {
    if (!scales(in, out[0].dims.d[1] == 61 ? 6 : 3, out, 1)) return -1;
    SphLookArgs a; memset(&a, 0, sizeof(a)); a.in = i[0]; a.d1 = i[1]; a.disp0 = i[2]; a.re = o[0]; a.B = (int)in[0].dims.d[0] / 2; a.H = (int)in[0].dims.d[2];
    if (out[0].dims.d[1] == 61) { a.ex = i[3]; a.l0 = i[4]; a.l1 = i[5]; a.ex_scale = in[3].type == DataType::kINT8 ? in[3].scale : 1.f; }
    a.re_type = typ(out[0].type); a.re_format = fmt(out[0].format); a.re_scale = out[0].type == DataType::kINT8 ? out[0].scale : 1.f; norm(a.n, p_, in[0]);
    const int rc = sph_look_launch(a, (int)in[0].dims.d[3], typ(in[0].type), fmt(in[0].format), s); if (rc) fprintf(stderr, "SphLook: launch failed (%d)\n", rc);
    return rc;
  }
};

template <class P> class Creator final : public IPluginCreatorV3One {
 public:
  Creator() {
    static const PluginField f[] = {{"gamma", nullptr, PluginFieldType::kFLOAT32, 64}, {"beta", nullptr, PluginFieldType::kFLOAT32, 64}, {"eps", nullptr, PluginFieldType::kFLOAT32, 1}, {"corr_scale", nullptr, PluginFieldType::kFLOAT32, 1},
                                    {"iters", nullptr, PluginFieldType::kINT32, 1}, {"mode", nullptr, PluginFieldType::kINT32, 1}, {"literal", nullptr, PluginFieldType::kINT32, 1}};
    fc_.nbFields = P::kFields; fc_.fields = f;
  }
  AsciiChar const* getPluginName() const noexcept override { return P::name(); }
  AsciiChar const* getPluginVersion() const noexcept override { return DEPTH_OPS_VERSION; }
  AsciiChar const* getPluginNamespace() const noexcept override { return ""; }
  PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
  IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override {
    Params p; memset(&p, 0, sizeof(p)); p.loaded = phase == TensorRTPhase::kRUNTIME; p.eps = 1e-5f; p.iters = 3; p.corr_scale = 1.f; bool g = false, b = false;
    for (int i = 0; i < fc->nbFields; i++) {
      const PluginField& f = fc->fields[i]; const std::string n = f.name; if (!f.data) continue;
      auto num = [&]() -> double { return f.type == PluginFieldType::kINT32 ? *(const int32_t*)f.data : f.type == PluginFieldType::kINT64 ? (double)*(const int64_t*)f.data : f.type == PluginFieldType::kFLOAT64 ? *(const double*)f.data : *(const float*)f.data; };
      if (n == "gamma" && f.length == 64) { memcpy(p.gamma, f.data, sizeof(p.gamma)); g = true; }
      else if (n == "beta" && f.length == 64) { memcpy(p.beta, f.data, sizeof(p.beta)); b = true; }
      else if (n == "eps") p.eps = (float)num(); else if (n == "corr_scale") p.corr_scale = (float)num(); else if (n == "iters") p.iters = (int)num(); else if (n == "mode") p.mode = (int)num(); else if (n == "literal") p.literal = (int)num();
    }
    if (!g || !b || p.iters < 2 || p.mode < 0 || p.mode > 1) { fprintf(stderr, "%s: attributes gamma / beta (64 floats) missing, or iters < 2, or mode not 0 / 1\n", P::name()); return nullptr; }
    return new (std::nothrow) P(p);
  }

 private:
  PluginFieldCollection fc_{};
};

template <class P> struct Register {
  Creator<P> creator;
  Register() { if (auto* r = getPluginRegistry()) r->registerCreator(creator, ""); }
  ~Register() { if (auto* r = getPluginRegistry()) r->deregisterCreator(creator); }
};
static Register<Match2> r1;
static Register<Look> r2;
}  // namespace sphm2
