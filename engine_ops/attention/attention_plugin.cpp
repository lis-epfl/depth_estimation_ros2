// TensorRT plugin (IPluginV3) "SphAttnFull" around the attention kernels, full and half column width. The attribute "kind" selects the part
// of the network, the sizes come from the input shapes:
//   kind 0  the multi-resolution transformer: z0 [N,64,56,128], z1 [N,64,28,64], z2 [N,128,14,W2], z3 [N,128,7,W2/2], weights -> its output [N,64,56,128]
//           (W2 = 32: full form; W2 = 16: half-column form; attribute "w1" = columns of its level 1, 0 = 2 W2)
//   kind 1  the four attention blocks of the pyramid's level 3: x [N,128,7,W], weights -> [N,128,7,W]                     (W = 16 or 8)
//   kind 2  levels 2-3 of the pyramid: output of enc2 [N,128,14,2W], weights -> level-3 output [N,128,7,W], fusion of level 2 [N,128,14,2W]
//   kind 3  fusion of the pyramid's level 1: output of enc1 [N,64,28,64], output of dec2 [N,128,14,32 or 16], weights -> [N,64,28,64]
//   kind 4  fusion of the pyramid's level 0: output of enc0 [N,64,56,128], output of dec1 [N,64,28,64], weights -> [N,64,56,128]
// The last input is the weight stream (int32 [n], a constant of the graph, made by the tool that prepares the graph). Tensors: fp16 HWC8 or int8 CHW32 in any combination.
// enqueue() only launches kernels (it can be captured into a CUDA graph). Registered by a static constructor: LD_PRELOAD or dlopen is enough.
#include <NvInferRuntime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include "../ops_version.h"
#include "attention.h"

using namespace nvinfer1;
extern "C" const SfApi* sf_api_r72();                                     // the kernels for 72 rows of cells (rows.h)
namespace {
constexpr char NAME[] = "SphAttnFull"; constexpr char VER[] = DEPTH_OPS_VERSION; constexpr int MAXT = 8;
struct Cfg { int32_t kind = 0; int32_t w1 = 0; bool loaded = false; };       // loaded: out of an engine file, not while one is built
int n_in(int k) { return k == 0 ? 4 : k == 3 || k == 4 ? 2 : 1; }
int n_out(int k) { return k == 2 ? 2 : 1; }
struct Sz { int N, H, W; };
const SfApi* api(int H) { const int r = rows_set(H); return r == 56 ? sf_api() : r == 72 ? sf_api_r72() : nullptr; }       // by the height of a tensor; nullptr: no kernels
// bytes of the weight stream of a part whose first input has H rows (0: no such part). The position tables of level 3 are longer with 9 rows than with 7
size_t weight_bytes(int k, int H) { const SfApi* a = api(H); if (!a) return 0; switch (k) { case 0: return sf_mrt_weight_bytes(); case 1: return a->pyr3_weight_bytes(); case 2: return a->pyr23_weight_bytes(); case 3: return sf_fuse_weight_bytes(1); case 4: return sf_fuse_weight_bytes(0); default: return 0; } }
Sz sz(const Dims& d) { return {static_cast<int>(d.d[0]), static_cast<int>(d.d[2]), static_cast<int>(d.d[3])}; }

class Plugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
 public:
  explicit Plugin(const Cfg& c) : c_(c) {}
  IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
    if (type == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
    if (type == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
    if (type == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
    return nullptr;
  }
  IPluginV3* clone() noexcept override { return new Plugin(c_); }
  AsciiChar const* getPluginName() const noexcept override { return NAME; }
  AsciiChar const* getPluginVersion() const noexcept override { return VER; }
  AsciiChar const* getPluginNamespace() const noexcept override { return ""; }

  // ---- build
  int32_t getNbOutputs() const noexcept override { return n_out(c_.kind); }
  int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t nin, DynamicPluginTensorDesc const*, int32_t nout) noexcept override {
    return nin == n_in(c_.kind) + 1 && nout == n_out(c_.kind) ? 0 : 1;
  }
  bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t nin, int32_t) noexcept override {
    const PluginTensorDesc& d = io[pos].desc;
    if (pos == nin - 1) return d.type == DataType::kINT32 && d.format == TensorFormat::kLINEAR;
    return (d.type == DataType::kHALF && d.format == TensorFormat::kHWC8) || (d.type == DataType::kINT8 && d.format == TensorFormat::kCHW32);
  }
  int32_t getOutputDataTypes(DataType* o, int32_t nout, const DataType* in, int32_t) const noexcept override { for (int i = 0; i < nout; ++i) o[i] = in[0]; return 0; }
  int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t nout, IExprBuilder& eb) noexcept override {
    for (int i = 0; i < nout; ++i) out[i] = in[0];
    if (c_.kind == 2) for (int d = 2; d < 4; ++d) out[0].d[d] = eb.operation(DimensionOperation::kFLOOR_DIV, *in[0].d[d], *eb.constant(2));
    return 0;
  }
  size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
    const Sz s = sz(in[0].desc.dims); const SfApi* a = api(s.H); if (!a) return 0;
    switch (c_.kind) {
      case 0: { const int W2 = sz(in[2].desc.dims).W; return a->mrt_workspace_bytes(s.N, w1(W2), W2, W2 / 2); }
      case 2: return a->fuse_workspace_bytes(s.N, 128, s.H / 2, s.W / 2);
      case 3: return a->fuse_workspace_bytes(s.N, 64, s.H / 2, sz(in[1].desc.dims).W);
      case 4: return a->fuse_workspace_bytes(s.N, 64, s.H / 2, 64);
      default: return 0;
    }
  }
  int32_t getFormatCombinationLimit() noexcept override { return 100; }

  // ---- runtime
  int32_t onShapeChange(PluginTensorDesc const* in, int32_t nin, PluginTensorDesc const*, int32_t nout) noexcept override {
    if (nin != n_in(c_.kind) + 1 || nout != n_out(c_.kind)) return 1;
    const Dims& w = in[nin - 1].dims; size_t n = 4; for (int i = 0; i < w.nbDims; ++i) n *= w.d[i];
    const size_t want = weight_bytes(c_.kind, sz(in[0].dims).H);
    if (n != want) { fprintf(stderr, "%s: weight stream has %zu bytes, the kernels of kind %d expect %zu\n", NAME, n, c_.kind, want); return 1; }
    const Sz a = sz(in[0].dims); bool ok = a.N > 0 && a.N % 2 == 0; const int R = rows_set(a.H);       // 56 or 72 rows of cells at level 0
    auto is = [&](int i, int C, int H, int W) { const Dims& d = in[i].dims; return d.nbDims == 4 && d.d[0] == a.N && d.d[1] == C && d.d[2] == H && d.d[3] == W; };
    switch (c_.kind) {
      case 0: { const int W2 = sz(in[2].dims).W; ok = ok && R && is(0, 64, R, 128) && is(1, 64, R / 2, 64) && (W2 == 32 || W2 == 16) && is(2, 128, R / 4, W2) && is(3, 128, R / 8, W2 / 2) && (w1(W2) == 64 || (w1(W2) == 32 && W2 == 16)); break; }
      case 1: ok = ok && (a.W == 16 || a.W == 8) && R && is(0, 128, R / 8, a.W); break;
      case 2: ok = ok && (a.W == 32 || a.W == 16) && R && is(0, 128, R / 4, a.W); break;
      case 3: { const int Wc = sz(in[1].dims).W; ok = ok && R && is(0, 64, R / 2, 64) && (Wc == 32 || Wc == 16) && is(1, 128, R / 4, Wc); break; }
      case 4: ok = ok && R && is(0, 64, R, 128) && is(1, 64, R / 2, 64); break;
      default: ok = false;
    }
    if (!ok) { fprintf(stderr, "%s: kind %d does not support input sizes N %d, %d x %d\n", NAME, c_.kind, a.N, a.H, a.W); return 1; }
    if (R == 72 && api(a.H)->init()) { fprintf(stderr, "%s: initialisation of the kernels for 72 rows failed\n", NAME); return 1; }       // (those for 56 rows: attachToContext)
    return 0;
  }
  int32_t enqueue(PluginTensorDesc const* id, PluginTensorDesc const* od, void const* const* in, void* const* out, void* ws, cudaStream_t st) noexcept override {
    const int k = c_.kind; const Sz a = sz(id[0].dims); const void* wt = in[n_in(k)]; const SfApi* F = api(a.H); if (!F) return 1;
    int f[MAXT]; float s[MAXT]; if (!tensors(id, od, f, s)) return 1;
    switch (k) {
      case 0: { const int W2 = sz(id[2].dims).W; return F->mrt(-1, in, out[0], f, f[4], s, 1.f / s[4], wt, ws, a.N, w1(W2), W2, W2 / 2, st); }
      case 1: return F->pyr3(in[0], out[0], nullptr, f[0], f[1], s[0], 1.f / s[1], wt, a.N, a.W, st);
      case 2: return F->pyr23(-1, in[0], out[0], out[1], f[0], f[1], f[2], s[0], 1.f / s[1], 1.f / s[2], wt, ws, a.N, a.W / 2, st);
      case 3: return F->fuse(-1, 1, in[0], in[1], out[0], f[0], f[1], f[2], s[0], s[1], 1.f / s[2], wt, ws, a.N, sz(id[1].dims).W, st);
      case 4: return F->fuse(-1, 0, in[0], in[1], out[0], f[0], f[1], f[2], s[0], s[1], 1.f / s[2], wt, ws, a.N, 64, st);
    }
    return 1;
  }
  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return sf_init() ? nullptr : clone(); }
  PluginFieldCollection const* getFieldsToSerialize() noexcept override {
    f_ = {PluginField("kind", &c_.kind, PluginFieldType::kINT32, 1), PluginField("w1", &c_.w1, PluginFieldType::kINT32, 1)};
    fc_.nbFields = static_cast<int32_t>(f_.size()); fc_.fields = f_.data(); return &fc_;
  }

 private:
  // Types and INT8 scales of the tensors as the engine uses them, from the run-time descriptors. What configurePlugin() gets as the scale of an OUTPUT is not
  // always the final one (TensorRT 10.9 gives the scale of the first input, or 1), and an output written with another scale is silently wrong.
  bool tensors(PluginTensorDesc const* in, PluginTensorDesc const* out, int* f, float* s) const {
    const int n = n_in(c_.kind);
    for (int i = 0; i < n + n_out(c_.kind); ++i) {
      const PluginTensorDesc& d = i < n ? in[i] : out[i - n]; const bool q = d.type == DataType::kINT8;
      f[i] = q ? 1 : 0; s[i] = q ? d.scale : 1.f;
      if (s[i] > 0.f && s[i] < 1e30f) continue;
      if (c_.loaded) { fprintf(stderr, "%s: tensor %d of a node of kind %d has no valid INT8 scale\n", NAME, i, c_.kind); return false; }
      s[i] = 1.f;                                                           // (while an engine is built TensorRT runs the kernels for their time only)
    }
    return true;
  }
  int w1(int W2) const { return c_.w1 ? c_.w1 : 2 * W2; }
  Cfg c_; std::vector<PluginField> f_; PluginFieldCollection fc_{};
};

class Creator : public IPluginCreatorV3One {
 public:
  Creator() {
    f_ = {PluginField("kind", nullptr, PluginFieldType::kINT32, 1), PluginField("w1", nullptr, PluginFieldType::kINT32, 1)};      // the attributes of the graph
    fc_.nbFields = 2; fc_.fields = f_.data();
  }
  IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override {
    Cfg c; c.loaded = phase == TensorRTPhase::kRUNTIME;
    for (int i = 0; fc && i < fc->nbFields; ++i) {
      const PluginField& f = fc->fields[i]; if (!f.data) continue;
      if (!strcmp(f.name, "kind")) c.kind = *static_cast<const int32_t*>(f.data);
      else if (!strcmp(f.name, "w1")) c.w1 = *static_cast<const int32_t*>(f.data);
    }
    return new Plugin(c);
  }
  PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
  AsciiChar const* getPluginName() const noexcept override { return NAME; }
  AsciiChar const* getPluginVersion() const noexcept override { return VER; }
  AsciiChar const* getPluginNamespace() const noexcept override { return ""; }

 private:
  std::vector<PluginField> f_; PluginFieldCollection fc_{};
};
struct Register {
  Creator creator;
  Register() { if (auto* r = getPluginRegistry()) r->registerCreator(creator, ""); }
  ~Register() { if (auto* r = getPluginRegistry()) r->deregisterCreator(creator); }
} reg_;
}  // namespace
