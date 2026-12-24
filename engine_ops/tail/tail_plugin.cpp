// TensorRT plugin (IPluginV3) around the kernels of the refiner, the verification stage and the up-sampling head, and of the feature pyramid's residual blocks. One plugin, "SphTail"; the attribute "kind" selects the part:
//   kind 1  input stage of the refiner: fused features [N,64,56,128], correlation samples 1 and 2 [N,9,56,128], the two logits [N,1,56,128] each, disparity features [N,96,56,128], weights
//           -> output of the first layer behind the concatenation [N,256,56,128], tanh of the context features [N,128,56,128]
//   kind 3  gated fusion of the refiner's U-Net at level 0: output of enc0 [N,128,56,128], output of dec1 [N,128,28,64], weights -> [N,128,56,128]
//   kind 4  the same at level 1: output of enc1 [N,128,28,64], output of dec2 [N,256,14,32], weights -> [N,128,28,64]
//   kind 5  recurrent unit of the refiner: state [N,32,56,128] int32 (the second output of kind 1 with hs = 1: 8-bit values with the step 1 / 127), output of dec0 [N,128,56,128], weights -> [N,128,56,128]
// attribute hs = 1 (kind 1): the second output is that internal 8-bit tensor (int32 [N,32,56,128], linear) instead of a tensor of the engine
//           hs = 1: weights with two zeros in every four consecutive inputs, stored without them (tail_recurrent_unit_sparse.cuh); the features must be int8 kCHW32
//   kind 6  residual block of the refiner's U-Net at level 0 (enc0, dec0: 3 x 3 - ReLU - 3 x 3 plus 1 x 1 - ReLU - 1 x 1): [N,128,56,128], weights -> [N,128,56,128]
//   kind 7  kind 1 (hs = 1) together with the disparity features and the 3 x 3 layer behind the concatenation: fused features, correlation samples 1 and 2, the two logits, disparity [N,1,56,128], weights
//           -> output of disp_corr_ctx_cat.2 as an internal tensor (int32 [N,34,56,128]: two steps per cell; read by a node of kind 6 with qi = 2), the internal state
//   kind 8  kind 7 with the gated fusion of the transformer's output and the feature pyramid (feat_fusion_layer) in front: transformer output, pyramid [2N,64,56,128] each (the first N images = left views are used), then as kind 7
//   kinds 7 and 8 with hs = 1: the first output is the tensor in front of the 3 x 3 layer behind the concatenation, [N,256,56,128] as a normal tensor of the engine
//   kind 9  verification stage and up-sampling head: output of SphLook [N,61,56,128], state [N,128,56,128], guide [N,64,56,128], weights -> the four corrections of the stage [N,4,56,128] (fp16 kLINEAR), logits [N,64,56,128] (fp16 kHWC8)
//   kind 10 residual block with 64 channels (feature pyramid): x [N,64,H,W], weights -> [N,64,H,W] and, with hs = 1, its 2 x 2 average [N,64,H/2,W/2]; H x W = 56 x 128 or 28 x 64;
//           3 x 3 weights with two zeros in every four consecutive inputs have a shorter weight stream (tail_pyramid_block_sparse.cuh): its size selects the kernels
//   kind 11 last layers of the update heads: h1, h2 [N,128,56,128], disparity and two logits [N,1,56,128] (fp16 kLINEAR), weights -> updated disparity and logits [N,1,56,128] (fp16 kLINEAR)
//   kind 12 the two attention blocks of the refiner's coarsest level: x [N,256,7,16], weights -> [N,256,7,16]
//   kind 13 1 x 1 branch of the refiner's residual blocks, the addition and the average behind it: x (input of the block), y (its 3 x 3 branch) [N,128,H,W], weights -> [N,128,H,W] and, with hs = 1, its
//           2 x 2 average [N,128,H/2,W/2]; H x W = 56 x 128 or 28 x 64; all tensors in the same format
//           kind 9 with hs = 1: one fixed 8-bit step for each hidden tensor (tail_verification8.cuh), the guide in fp16 HWC8
//           kind 9 with hs = 1 and qo = 1: TWO VALUES PER CELL: logits [N,144,56,128]: 0 .. 63 = shares of the cells' answers as without qo, 64 .. 127 = shares of their other hypotheses in the same order,
//           128 = logit of the other hypothesis' confidence, 129 = of its visibility, 130 = its correction in cells, 131 .. 143 unused;
//           qo = 2: logits [N,160,56,128], 144 .. 159 = trust of each of the cell's 4 x 4 output pixels: added to the logit of the blended confidence;
//           qo = 3: logits [N,176,56,128], 160 .. 175 = features for the comparison of the pictures behind the engine (../../src/direct_stages.cu, ds_align)
//           kind 9 with hs = 1 and the fusion in kind 8: 3 x 3 weights with two zeros in every four consecutive inputs have a shorter weight stream (tail_sparse_layers.cuh): its size selects the kernels
// kinds 10, 13 and 9 with hs = 1: the hidden values have fixed 8-bit steps from the calibration file (part of the weight stream)
// attributes qi / qo = 1: the feature input (kind 5: the second input) / the output is an internal tensor between two of these nodes: int32 [N,33,56,128] = 8-bit values with one step per cell (kinds 3, 6 -> 6, 5)
// attribute rev = 1: layout of the weight streams (written by the tool that prepares the graph). The last input is the weight stream (int32 [n], a constant of the graph).
// Feature tensors: fp16 kHWC8 (= [N][H][W][C]) or int8 kCHW32 in any combination; correlation samples and logits: fp16 kLINEAR.
// enqueue() only launches kernels (it can be captured into a CUDA graph). Registered by a static constructor: LD_PRELOAD or dlopen is enough.
#include <NvInferRuntime.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "../ops_version.h"
#include "tail.h"

using namespace nvinfer1;
extern "C" const StApi* st_api_r72();                                     // the kernels for 72 rows of cells (rows.h)
namespace {

constexpr char NAME[] = "SphTail"; constexpr char VER[] = DEPTH_OPS_VERSION; constexpr int MAXT = 12, REV = 1;

struct Cfg { int32_t kind = 0; int32_t rev = 1; int32_t hs = 0; int32_t qi = 0; int32_t qo = 0; bool loaded = false; };       // loaded: out of an engine file, not while one is built
int n_in(int k) { return k == ST_CATF ? 7 : k == ST_HEAD ? 3 : k == ST_REFIN || k == ST_CAT ? 6 : k == ST_RES || k == ST_RB || k == ST_L3 ? 1 : k == ST_UPD ? 5 : 2; }          // (kind 13: 2)
bool q8s(const Cfg& c, int i) { return (c.kind == ST_CAT && i == 6 && !c.hs) || (c.kind == ST_CATF && i == 7 && !c.hs) || (c.qi && ((c.kind == ST_GRU && i == 1) || (c.kind == ST_RES && i == 0))) || (c.qo && ((c.kind == ST_RES && i == 1) || (c.kind == ST_UFUSE0 && i == 2))); }
int n_out(const Cfg& c) { const int k = c.kind; if (k == ST_RB || k == ST_SKIP) return 1 + (c.hs != 0); if (k == ST_UPD) return 3; return k == ST_REFIN || k == ST_CAT || k == ST_CATF || k == ST_HEAD ? 2 : 1; }
bool plane(int k, int i) { return (k == ST_REFIN && i >= 1 && i <= 4) || (k == ST_CAT && i >= 1 && i <= 5) || (k == ST_CATF && i >= 2 && i <= 6) || (k == ST_HEAD && i == 3) || (k == ST_UPD && i >= 2); }                                      // inputs that are fp16 planes
bool word(const Cfg& c, int i) { return (c.kind == ST_REFIN && c.hs && i == 7) || (c.kind == ST_CAT && i == 7) || (c.kind == ST_CATF && i == 8) || (c.kind == ST_GRU && i == 0) || q8s(c, i); }        // the internal state and Q8S tensors; i counts the inputs without the weights, then the outputs
size_t weight_bytes(int k, int hs = 0) { return static_cast<size_t>(st_weight_bytes(k, hs)); }
size_t sparse_bytes(const Cfg& c) { return static_cast<size_t>(c.kind == ST_RB ? st_rb_sparse_weight_bytes() : st_sparse_weight_bytes(c.kind, c.hs)); }       // stream of the form with 2:4 sparse 3 x 3 layers, 0: none

const StApi* api(const Dims& d) { const int r = d.nbDims == 4 ? rows_set(static_cast<int>(d.d[2])) : 0; return r == 56 ? st_api() : r == 72 ? st_api_r72() : nullptr; }       // by the height of a tensor; nullptr: no kernels

class Plugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
 public:
  explicit Plugin(const Cfg& c, int sms = 0) : c_(c), sms_(sms) {}
  IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
    if (type == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
    if (type == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
    if (type == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
    return nullptr;
  }
  IPluginV3* clone() noexcept override { return new Plugin(c_, sms_); }
  AsciiChar const* getPluginName() const noexcept override { return NAME; }
  AsciiChar const* getPluginVersion() const noexcept override { return VER; }
  AsciiChar const* getPluginNamespace() const noexcept override { return ""; }

  // ---- build
  int32_t getNbOutputs() const noexcept override { return n_out(c_); }
  int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t nin, DynamicPluginTensorDesc const*, int32_t nout) noexcept override {
    return nin == n_in(c_.kind) + 1 && nout == n_out(c_) ? 0 : 1;
  }
  bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t nin, int32_t) noexcept override {
    const PluginTensorDesc& d = io[pos].desc;
    if (pos == nin - 1 || word(c_, pos < nin ? pos : pos - 1)) return d.type == DataType::kINT32 && d.format == TensorFormat::kLINEAR;
    if (c_.kind == ST_SKIP && pos > 0 && (d.type != io[0].desc.type || d.format != io[0].desc.format)) return false;
    if (c_.kind == ST_GRU && c_.hs && pos == 1) return d.type == DataType::kINT8 && d.format == TensorFormat::kCHW32;       // the sparse kernels read int8 features only
    if (c_.kind == ST_HEAD && c_.hs && pos == 2) return d.type == DataType::kHALF && d.format == TensorFormat::kHWC8;         // the guide: its 8-bit step belongs to the weights
    if (c_.kind == ST_HEAD && pos == nin + 1) return d.type == DataType::kHALF && d.format == TensorFormat::kHWC8;
    if (plane(c_.kind, pos < nin ? pos : pos - 1)) return d.type == DataType::kHALF && d.format == TensorFormat::kLINEAR;
    return (d.type == DataType::kHALF && d.format == TensorFormat::kHWC8) || (d.type == DataType::kINT8 && d.format == TensorFormat::kCHW32);
  }
  int32_t getOutputDataTypes(DataType* o, int32_t nout, const DataType* in, int32_t) const noexcept override { for (int i = 0; i < nout; ++i) o[i] = c_.kind == ST_HEAD ? in[0] : c_.kind == ST_RB || c_.kind == ST_SKIP ? (in[0] == DataType::kINT8 ? DataType::kFLOAT : in[0]) : word(c_, n_in(c_.kind) + i) ? DataType::kINT32 : c_.kind == ST_GRU && !c_.qi ? in[1] : c_.kind == ST_GRU || (c_.kind == ST_RES && c_.qi) ? DataType::kFLOAT : in[0]; return 0; }
  int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t nout, IExprBuilder& eb) noexcept override {
    for (int i = 0; i < nout; ++i) out[i] = in[c_.kind == ST_GRU ? 1 : c_.kind == ST_CATF || c_.kind == ST_UPD ? 2 : 0];
    if (c_.kind == ST_REFIN) { out[0].d[1] = eb.constant(256); out[1].d[1] = eb.constant(c_.hs ? 32 : 128); }
    else if (c_.kind == ST_HEAD) { out[0].d[1] = eb.constant(4); out[1].d[1] = eb.constant(c_.qo ? 128 + 16 * c_.qo : 64); }
    else if (c_.kind == ST_RB || c_.kind == ST_SKIP) { if (nout > 1) for (int i = 2; i < 4; ++i) out[1].d[i] = eb.operation(DimensionOperation::kFLOOR_DIV, *in[0].d[i], *eb.constant(2)); }
    else if (c_.kind == ST_CAT || c_.kind == ST_CATF) { out[0].d[1] = eb.constant(c_.hs ? 256 : 34); out[1].d[1] = eb.constant(32); }
    else if (c_.kind == ST_GRU || c_.kind == ST_RES || c_.qo) out[0].d[1] = eb.constant(c_.qo ? 33 : 128);
    return 0;
  }
  size_t getWorkspaceSize(DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override {
    const Dims& d = in[c_.kind == ST_CATF ? 2 : 0].desc.dims; const StApi* a = api(d); if (!a) return 0;
    if (c_.kind == ST_RB) return a->rb_workspace_bytes(static_cast<int>(in[0].desc.dims.d[0]), static_cast<int>(in[0].desc.dims.d[2]));
    if (c_.kind == ST_SKIP) return a->skip_workspace_bytes(static_cast<int>(in[0].desc.dims.d[0]), static_cast<int>(in[0].desc.dims.d[2]));
    if (c_.kind == ST_HEAD && c_.hs) return a->head8_workspace_bytes(static_cast<int>(in[0].desc.dims.d[0]));
    return a->workspace_bytes(c_.kind, static_cast<int>(d.d[0]));
  }
  int32_t getFormatCombinationLimit() noexcept override { return 100; }

  // ---- runtime
  int32_t onShapeChange(PluginTensorDesc const* in, int32_t nin, PluginTensorDesc const*, int32_t) noexcept override {
    if (nin != n_in(c_.kind) + 1 || !sizes(in)) return 1;
    if (c_.kind == ST_CATF && (in[0].dims.d[0] < in[2].dims.d[0] || in[1].dims.d[0] < in[2].dims.d[0])) { fprintf(stderr, "SphTail: kind 8 needs at least as many images of the features as correlation samples\n"); return 1; }
    const Dims& w = in[nin - 1].dims; size_t n = 4; for (int i = 0; i < w.nbDims; ++i) n *= w.d[i];
    const int form = c_.kind == ST_HEAD && c_.hs && c_.qo ? 1 + c_.qo : c_.hs; if (n != weight_bytes(c_.kind, form) && (form >= 2 || n != sparse_bytes(c_))) { fprintf(stderr, "SphTail: weight stream has %zu bytes, the kernels of kind %d expect %zu\n", n, c_.kind, weight_bytes(c_.kind, form)); return 1; }
    const StApi* a = api(in[c_.kind == ST_CATF ? 2 : 0].dims); if (a != st_api() && a->init()) { fprintf(stderr, "SphTail: initialisation of the kernels for 72 rows failed\n"); return 1; }       // (those for 56 rows: attachToContext)
    return 0;
  }
  int32_t enqueue(PluginTensorDesc const* id, PluginTensorDesc const* od, void const* const* in, void* const* out, void* ws, cudaStream_t st) noexcept override {
    const int k = c_.kind, n = n_in(k), N = static_cast<int>(id[k == ST_CATF ? 2 : 0].dims.d[0]); const void* wt = in[n];
    int f[MAXT]; float s[MAXT]; if (!tensors(id, od, f, s)) return 1;
    const bool sp = static_cast<size_t>(ints(id[n].dims)) * 4 == sparse_bytes(c_); const StApi* F = api(id[k == ST_CATF ? 2 : 0].dims); if (!F) return 1;
    switch (k) {
      case ST_REFIN: return F->refin(in[0], in[1], in[2], in[3], in[4], in[5], out[0], out[1], f[0], f[5], f[6], f[7], s[0], s[5], 1.f / s[6], 1.f / s[7], wt, N, sms_, st);
      case ST_CAT: return F->cat(in[0], in[1], in[2], in[3], in[4], in[5], out[0], out[1], f[0], s[0], nullptr, f[6], 1.f / s[6], wt, ws, N, sms_, st);
      case ST_CATF: return F->catf(in[0], in[1], in[2], in[3], in[4], in[5], in[6], out[0], out[1], f[0], f[1], s[0], s[1], f[7], 1.f / s[7], wt, ws, N, sms_, st, sp);
      case ST_HEAD: if (c_.hs && sp) return F->head_sparse(in[0], in[1], in[2], out[0], out[1], f[0], f[1], s[0], s[1], wt, ws, N, sms_, st); if (c_.hs) return F->head8(in[0], in[1], in[2], out[0], out[1], f[0], f[1], s[0], s[1], wt, ws, N, sms_, st, c_.qo); return F->head(in[0], in[1], in[2], out[0], out[1], f[0], f[1], f[2], s[0], s[1], s[2], wt, ws, N, sms_, st);
      case ST_GRU: if (c_.hs) return F->gru_sparse(in[0], in[1], out[0], f[1], f[2], s[1], 1.f / s[2], wt, ws, N, sms_, st); return F->gru(in[0], in[1], out[0], f[1], f[2], s[1], 1.f / s[2], wt, ws, N, sms_, st);
      case ST_RES: return F->res(in[0], out[0], f[0], f[1], s[0], 1.f / s[1], wt, ws, N, sms_, st);
      case ST_RB: return (sp ? F->rb_sparse : F->rb)(in[0], out[0], c_.hs ? out[1] : nullptr, f[0], f[1], f[2], s[0], 1.f / s[1], c_.hs ? 1.f / s[2] : 1.f, wt, ws, N, static_cast<int>(id[0].dims.d[2]), sms_, st);
      case ST_SKIP: return F->skip(in[0], in[1], out[0], c_.hs ? out[1] : nullptr, f[0], s[0], s[1], 1.f / s[2], c_.hs ? 1.f / s[3] : 1.f, wt, ws, N, static_cast<int>(id[0].dims.d[2]), sms_, st);
      case ST_UPD: return F->upd(in[0], in[1], in[2], in[3], in[4], out[0], out[1], out[2], f[0], f[1], s[0], s[1], wt, ws, N, sms_, st);
      case ST_L3: return F->l3(in[0], out[0], f[0], f[1], s[0], 1.f / s[1], wt, ws, N, sms_, st);
      case ST_UFUSE0: case ST_UFUSE1: return F->ufuse(k - ST_UFUSE0, in[0], in[1], out[0], f[0], f[1], f[2], s[0], s[1], 1.f / s[2], wt, ws, N, sms_, st);
    }
    return 1;
  }
  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override {
    int dev = 0, sms = 0; if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || st_init() != 0) { fprintf(stderr, "SphTail: initialisation failed\n"); return nullptr; }
    return new Plugin(c_, sms);
  }
  PluginFieldCollection const* getFieldsToSerialize() noexcept override {
    f_ = {PluginField("kind", &c_.kind, PluginFieldType::kINT32, 1), PluginField("rev", &c_.rev, PluginFieldType::kINT32, 1), PluginField("hs", &c_.hs, PluginFieldType::kINT32, 1), PluginField("qi", &c_.qi, PluginFieldType::kINT32, 1), PluginField("qo", &c_.qo, PluginFieldType::kINT32, 1)};
    fc_.nbFields = static_cast<int32_t>(f_.size()); fc_.fields = f_.data(); return &fc_;
  }

 private:
  static int64_t ints(const Dims& d) { int64_t n = 1; for (int i = 0; i < d.nbDims; ++i) n *= d.d[i]; return n; }
  // the input sizes the kernels are written for (the number of images is free)
  bool sizes(PluginTensorDesc const* in) const {
    struct S { int c, h, w; }; const int k = c_.kind; const Dims& a = in[k == ST_CATF ? 2 : 0].dims; const int R = a.nbDims == 4 ? rows_set(static_cast<int>(a.d[2])) : 0;       // 56 or 72 rows of cells at level 0
    if (!R) { fprintf(stderr, "SphTail: kind %d: no kernels for tensors of %d rows (levels of 56 or 72 rows of cells only)\n", k, a.nbDims == 4 ? static_cast<int>(a.d[2]) : 0); return false; }
    for (int i = 0; i < n_in(k); ++i) {
      S s{128, R, 128};                                                     // residual block, fine input of the fusion of level 0, features of the recurrent unit
      if (k == ST_REFIN || k == ST_CAT) s.c = i == 0 ? 64 : i <= 2 ? 9 : i == 5 && k == ST_REFIN ? 96 : 1;
      if (k == ST_CATF) s.c = i <= 1 ? 64 : i <= 3 ? 9 : 1;
      if (k == ST_HEAD) s.c = i == 0 ? 61 : i == 1 ? 128 : 64;
      if ((k == ST_UFUSE0 && i == 1) || (k == ST_UFUSE1 && i == 0)) s = {128, R / 2, 64};
      if (k == ST_UFUSE1 && i == 1) s = {256, R / 4, 32};
      if (k == ST_GRU && i == 0) s.c = 32;                                  // (int32: 128 channels of 8 bits)
      if (k == ST_RB) { s.c = 64; if (a.nbDims == 4 && a.d[2] == R / 2) s = {64, R / 2, 64}; }
      if (k == ST_SKIP && a.nbDims == 4 && a.d[2] == R / 2) s = {128, R / 2, 64};
      if (k == ST_UPD && i >= 2) s.c = 1;
      if (k == ST_L3) s = {256, R / 8, 16};
      if (q8s(c_, i)) s.c = c_.qi == 2 ? 34 : 33;
      const Dims& d = in[i].dims;
      const bool images = d.nbDims == 4 && d.d[0] > 0 && (k == ST_CATF && i <= 1 ? d.d[0] >= a.d[0] : d.d[0] == a.d[0]);      // (kind 8 reads the first N images of the features)
      if (images && d.d[1] == s.c && d.d[2] == s.h && d.d[3] == s.w) continue;
      fprintf(stderr, "SphTail: input %d of a node of kind %d must be N x %d x %d x %d\n", i, k, s.c, s.h, s.w); return false;
    }
    return true;
  }
  // Types and INT8 scales of the tensors as the engine uses them, from the run-time descriptors. What configurePlugin() gets as the scale of an OUTPUT is not
  // always the final one (TensorRT 10.9 gives the scale of the first input, or 1), and an output written with another scale is silently wrong.
  bool tensors(PluginTensorDesc const* in, PluginTensorDesc const* out, int* f, float* s) const {
    const int n = n_in(c_.kind);
    for (int i = 0; i < n + n_out(c_); ++i) {
      const PluginTensorDesc& d = i < n ? in[i] : out[i - n];
      f[i] = q8s(c_, i) ? (i == 0 && c_.qi == 2 ? Q8S2 : 5) : d.type == DataType::kHALF ? F16HWC : I8C32; s[i] = word(c_, i) ? 1.f / 127.f : d.type == DataType::kINT8 ? d.scale : 1.f;
      if (s[i] > 0.f && s[i] < 1e30f) continue;
      if (c_.loaded) { fprintf(stderr, "%s: tensor %d of a node of kind %d has no valid INT8 scale\n", NAME, i, c_.kind); return false; }
      s[i] = 1.f;                                                           // (while an engine is built TensorRT runs the kernels for their time only)
    }
    return true;
  }
  Cfg c_; int sms_ = 0; std::vector<PluginField> f_; PluginFieldCollection fc_{};
};

class Creator : public IPluginCreatorV3One {
 public:
  Creator() {
    f_ = {PluginField("kind", nullptr, PluginFieldType::kINT32, 1), PluginField("rev", nullptr, PluginFieldType::kINT32, 1), PluginField("hs", nullptr, PluginFieldType::kINT32, 1), PluginField("qi", nullptr, PluginFieldType::kINT32, 1), PluginField("qo", nullptr, PluginFieldType::kINT32, 1)};
    fc_.nbFields = 5; fc_.fields = f_.data();      // the attributes of the graph
  }
  IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override {
    Cfg c; c.loaded = phase == TensorRTPhase::kRUNTIME;
    for (int i = 0; fc && i < fc->nbFields; ++i) {
      const PluginField& f = fc->fields[i]; if (!f.data) continue;
      if (!strcmp(f.name, "kind")) c.kind = *static_cast<const int32_t*>(f.data);
      else if (!strcmp(f.name, "rev")) c.rev = *static_cast<const int32_t*>(f.data);
      else if (!strcmp(f.name, "hs")) c.hs = *static_cast<const int32_t*>(f.data);
      else if (!strcmp(f.name, "qi")) c.qi = *static_cast<const int32_t*>(f.data);
      else if (!strcmp(f.name, "qo")) c.qo = *static_cast<const int32_t*>(f.data);
    }
    if (c.rev != REV || weight_bytes(c.kind) == 0) { fprintf(stderr, "SphTail: node of kind %d, revision %d; this library knows the kinds 1 and 3 - 13 of revision %d\n", c.kind, c.rev, REV); return nullptr; }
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
