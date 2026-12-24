#!/usr/bin/env python3
"""Build a TensorRT engine of the depth network on THIS machine (engines are specific to the GPU model and the TensorRT version).

    python3 scripts/build_engine.py                 # this script's default: network f8 at twice the column rate (it takes over where f10 or f9 cannot run),
                                                    # models/f8_b224_s2d_c20.onnx -> models/f8_b224_s2d_c20.plan (depth modes f7, refine)
    python3 scripts/build_engine.py --columns 1     # f8 at the standard column rate: models/f8_b224_s2d.onnx -> models/f8_b224_s2d.plan
    python3 scripts/build_engine.py --scope t6s     # -> models/f8_b224_s2d_t6s.plan (depth mode refine4, standard column rate)
    python3 scripts/build_engine.py --network f7 [--scope t6s]     # the first network: models/f7_b224_s2d.onnx -> models/f7_b224_s2d[_t6s].plan
    python3 scripts/build_engine.py --precision fp16 --force
    python3 scripts/build_engine.py --network f9    # network f9, a FAST engine (docs/engines.md; --fast is another name for it):
                                                    # models/f9_b224_s2d_c20_ops.onnx -> models/f9_b224_s2d_c20_ops.plan
    python3 scripts/build_engine.py --network f10   # network f10, the other fast engine: the same with f10_ in place of f9_

--network f9, f10: a network at twice the column rate with parts of it replaced by the package's own CUDA kernels (TensorRT plugins in
  libdepth_engine_ops.so: BUILD THE PACKAGE FIRST; the script looks for the library next to itself and in the workspace's build and install
  folders, or takes it from --ops-lib or the environment variable DEPTH_ENGINE_OPS). The graph, its INT8 ranges and its lists of FP16 layers are the files
  models/f9_b224_s2d_c20_ops.* (f10_...); the engine and the library must have the same kernel version (engine_ops/ops_version.h), else the engine is refused.
--precision mixed (default): the deployed recipe for the Jetson Orin NX. The stem and the transformer run in FP16 (with --scope t6s, the engine
  of depth mode refine4, they may use INT8 too); the feature pyramid, fusion,
  context, initial-disparity, refiner and head layers may run in INT8 with the calibration ranges shipped in models/f7_b224_s2d.calib.cache
  (made with TensorRT 10.3 on an Orin NX from 200 training-distribution image sets). A few layers listed in *.fp16_layers.txt stay FP16 and the
  refiner's last convolution keeps an unquantised output (*.float_out_layers.txt). About 34 ms per four-camera set on an Orin NX at 612 MHz.
--precision fp16: FP16 everywhere. Slightly more accurate, slower: 45.5 ms of GPU per set on an Orin NX (about 22 Hz) instead of 37.2 ms.
  Use it on other GPUs or other TensorRT versions, where the INT8 ranges are not guaranteed to apply.

Needs the `tensorrt` Python module (part of JetPack). A first FP16 build takes about 16 minutes on an Orin NX; the timing cache written next
to the engine makes later builds faster. On TensorRT 10.3 the mixed build can crash without a warm timing cache (a TensorRT bug while timing
one INT8 layout); scripts/download_models.py then falls back to FP16. Nothing is downloaded. On an Orin with TensorRT 10.3, scripts/download_models.py installs the shipped
engine instead (no build)."""
import argparse
import hashlib
import json
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(os.path.dirname(HERE), 'models')
NAME = 'f7_b224_s2d'
FASTS = {'f10': 'f10_b224_s2d_c20_ops', 'f9': 'f9_b224_s2d_c20_ops'}      # the networks that run on a fast engine (rounds 37 and 39): their files, models/<FAST>.*
FAST = FASTS['f9']                                         # the one at work (main(), download_models.py)
OPS_LIB = 'libdepth_engine_ops.so'
GROUPS = ('cnn_backbone', 'feat_pyramid', 'transformer', 'feat_fusion_layer', 'ctx_feat', 'disp_init', 'refiner', 'up_head')
# groups whose layers may run in INT8 (mixed precision), per engine scope: "default" = the engine of the f7 / refine modes (stem and
# transformer FP16); "t6s" (round 27) = every group, the FP16 pins of *.fp16_layers.txt still apply: 1.3 ms faster on an Orin NX at
# 612 MHz, the engine of depth mode refine4 (models/f7_b224_s2d_t6s.plan)
STEM_IN, GUIDE_IN = 'stem_', 'guide_'                     # round 37: a graph without the stem starts from the tensors stem_<c> and guide_<c>, which the
#                                                           package's stem kernels compute; <c> = zlib.crc32 of the .stm file that belongs to it
INT8_SCOPES = {'default': ('feat_pyramid', 'feat_fusion_layer', 'ctx_feat', 'disp_init', 'refiner', 'up_head'),
               't6s': ('cnn_backbone', 'feat_pyramid', 'transformer', 'feat_fusion_layer', 'ctx_feat', 'disp_init', 'refiner', 'up_head')}
ENGINE_FILE = {'default': NAME + '.plan', 't6s': NAME + '_t6s.plan'}                     # in models/, what the node loads per scope
SHIPPED_FILE = {'default': NAME + '.orin_trt10.3.plan', 't6s': NAME + '_t6s.orin_trt10.3.plan'}   # prebuilt for Jetson Orin + TensorRT 10.3
ONNX_MD5 = '2358b2aa2750a3b30694cee436c57e1f'
# Round 35: two sets of weights of the same architecture (launch argument / ROS parameter `network`). NAME, ENGINE_FILE, SHIPPED_FILE
# and ONNX_MD5 above are those of "f7". The pinned-layer lists are the same for both; the timing cache is shared (same layers). These are the standard engines;
# networks f9 and f10 are not in this list: they exist as fast engines only, and models/<FAST>.json holds the checksums of their files.
NETWORKS = {'f7': dict(name=NAME, md5=ONNX_MD5, what='F7 (trained with synthetic pictures only)'),
            'f8': dict(name='f8_b224_s2d', md5='a1e0272c9418eb4ba12023107ec3c13c', md5_c20='383a5771f0095c56fbf0ea2e27e2b213',
                       what='F8 = the F7 architecture trained with real pictures too; the default network')}
DEFAULT_NET = 'f8'                                   # the network that takes over where f10 or f9 cannot run (the launch files' default until 2026-12-24; since then it is f10)
# Round 36, --columns: the same network at twice the column rate (models/<name>_c20.onnx: input_lr [8,48,112,256], outputs [4,...]
# on 128 columns); the node's columns setting 2 (the default with network f8) loads models/<name>_c20.plan. Same calibration ranges
# and FP16 list (the layers are the same, only wider). The file of f8 carries weights trained for that view (round 36); f7 has
# none. The form at 1.5 times the column rate (_c15, input_lr [8,48,112,192]) is supported by the code; its weights are not released.
COLUMN_TAG = {1.5: '_c15', 2.0: '_c20'}


def default_columns(network, scope='default'):
    """The node's rule: twice the column rate where the network has weights for it and the mode is f7 or refine (scope default)."""
    return 2.0 if scope == 'default' and 'md5_c20' in NETWORKS[network] else 1.0


def engine_file(network, scope='default', columns=1.0):
    return NETWORKS[network]['name'] + ('' if scope == 'default' else '_' + scope) + COLUMN_TAG.get(float(columns), '') + '.plan'


def shipped_file(network, scope='default', columns=1.0):
    return NETWORKS[network]['name'] + ('' if scope == 'default' else '_' + scope) + COLUMN_TAG.get(float(columns), '') + '.orin_trt10.3.plan'


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def lines(path):
    return set(x.strip() for x in open(path).read().splitlines() if x.strip())


# ------------------------------------------------------------------------------------------------- round 37: the fast engine --
def read_json(path):
    """the dict in a small .json file; {} if it is missing or damaged (cut off by a power loss or a full disk, say)"""
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as ex:
        print(f'WARNING: {path} cannot be read ({ex}): it is taken as missing')
        return {}


def write_json(path, d):
    """through a second file, so that a power loss or a full disk never leaves half of it"""
    with open(path + '.tmp', 'w') as f:
        json.dump(d, f, indent=1)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + '.tmp', path)


def intact(path):
    """False if the note <path>.json holds a checksum (download_models.py and this script write it) that the file does not have: the node refuses such an engine"""
    note = read_json(path + '.json')
    want = note.get('shipped_md5', note.get('md5'))
    return not isinstance(want, str) or md5(path) == want


def manifest():
    """models/<FAST>.json: the md5 of every released file of the fast engine and the version of the kernels they belong to; {} if it is missing"""
    d = read_json(os.path.join(MODELS, FAST + '.json'))
    return d if isinstance(d.get('md5'), dict) and d.get('kernels') else {}


def cut_off(path):
    """why a shared library cannot be whole ('' = no objection): loading one whose end is missing kills the process with SIGBUS, without a message"""
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        h = f.read(64)
        if len(h) < 64:
            return f'it is cut off: {size} bytes'
        if h[:5] != b'\x7fELF\x02':
            return ''                                    # no 64-bit ELF file: the loader says so itself
        phoff, shoff = struct.unpack('<2Q', h[32:48])
        phsize, phnum, shsize, shnum = struct.unpack('<4H', h[54:62])
        end = max(phoff + phnum * phsize, shoff + shnum * shsize)
        if size >= end:
            f.seek(phoff)
            for _ in range(phnum):
                s = f.read(phsize)
                if struct.unpack('<I', s[:4])[0] == 1:   # PT_LOAD: offset and size in the file
                    end = max(end, sum(struct.unpack('<Q', s[k:k + 8])[0] for k in (8, 32)))
    return '' if size >= end else f'it is cut off: {size} of at least {end} bytes'


def find_ops(path=''):
    """the kernel library: the given file, $DEPTH_ENGINE_OPS, next to this script (installed package), the build or install folder of the
    workspace this package lies in, or a sourced workspace; '' = not found (the package is not built yet)"""
    path = path or os.environ.get('DEPTH_ENGINE_OPS', '')
    if path:
        return path if os.path.exists(path) else ''
    pkg = 'depth_estimation_ros2'
    places = [HERE]
    for d in (HERE, os.path.dirname(os.path.realpath(__file__))):          # (a workspace may hold links to the package)
        while d != os.path.dirname(d):
            d = os.path.dirname(d)
            places += [os.path.join(d, 'build', pkg), os.path.join(d, 'install', pkg, 'lib', pkg), os.path.join(d, 'install', 'lib', pkg)]
    places += [os.path.join(p, 'lib', pkg) for p in os.environ.get('AMENT_PREFIX_PATH', '').split(':') if p]
    for p in places:
        if os.path.exists(os.path.join(p, OPS_LIB)):
            return os.path.join(p, OPS_LIB)
    return ''


def load_ops(path=''):
    """registers the kernels with TensorRT in this process and returns (file, version); (None, reason) if that is not possible"""
    import ctypes
    import tensorrt  # noqa: F401  (loads TensorRT's own library first)
    f = find_ops(path)
    if not f:
        return None, f'the kernel library {path or OPS_LIB} was not found: build the package first (colcon build), or give the file with --ops-lib'
    cut = cut_off(f)
    if cut:
        return None, f'the kernel library {f} is damaged ({cut}): rebuild the package on this machine'
    try:
        lib = ctypes.CDLL(f)
        lib.depth_engine_ops_version.restype = ctypes.c_char_p
        return f, lib.depth_engine_ops_version().decode()
    except (OSError, AttributeError) as ex:
        return None, f'the kernel library {f} cannot be loaded ({ex}): rebuild the package on this machine'


def graph_ops_version(onnx):
    """the kernel version the custom nodes of a graph ask for (plugin_version); read from the file's text, no onnx module needed"""
    import re
    blob = open(onnx, 'rb').read()
    return sorted(set(m.decode() for m in re.findall(rb'plugin_version[^A-Za-z0-9]{1,6}(r[0-9]+-[0-9a-f]{3,8})', blob)))


def ltype(layer):
    return str(layer.type).split('.')[-1]


def head_nodes(layers):
    """the head's own top-level nodes (first part of their names) between its inputs and the logits: its convolutions, their Relu and the
    concatenation in front of them. The standard engine keeps them in FP16 because they have no module name"""
    by_out = {l.get_output(j).name: l for l in layers for j in range(l.num_outputs) if l.get_output(j) is not None}
    names = set()
    for l in layers:
        if l.name not in ('/c0/Conv', '/c1/Conv', '/hrc/Conv', '/cg/Conv', '/g/Conv'):
            continue
        names.add(l.name.split('/')[1])
        up = by_out.get(l.get_input(0).name)
        while up is not None and ltype(up) in ('ACTIVATION', 'CONCATENATION', 'SHUFFLE', 'ELEMENTWISE') and up.name.startswith('/') and up.name.count('/') == 1:
            names.add(up.name.split('/')[1])
            if ltype(up) == 'CONCATENATION':
                break
            up = by_out.get(up.get_input(0).name)
    return names


def read_ranges(path):
    """{tensor: largest absolute value} of a calibration cache"""
    d = {}
    try:
        for ln in open(path, 'rb').read().decode(errors='replace').splitlines()[1:]:
            if ': ' in ln:
                k, v = ln.rsplit(': ', 1)
                d[k] = struct.unpack('!f', bytes.fromhex(v))[0] * 127
    except (ValueError, struct.error) as ex:
        stop(f'the file with the INT8 ranges {path} is damaged ({ex}): restore it from the repository')
    if not d:
        stop(f'the file with the INT8 ranges {path} holds no range: restore it from the repository')
    return d


def fill_ranges(ranges, layers, trt):
    """adds the ranges of the tensors that TensorRT's parser makes itself (without one, a layer cannot use INT8): constants = their largest
    value; shuffles, casts, slices, poolings ... = their input; '<node>_output' = the ONNX tensor '<node>_output_0'"""
    import numpy as np
    keep = ('SHUFFLE', 'CAST', 'IDENTITY', 'SLICE', 'UNSQUEEZE', 'SQUEEZE', 'RESIZE', 'GATHER', 'POOLING')
    r, missing = dict(ranges), []
    for l in layers:
        ty = ltype(l)
        for j in range(l.num_outputs):
            t = l.get_output(j)
            if t is None or t.name in r or t.dtype not in (trt.float32, trt.float16):
                continue
            src = [l.get_input(i).name for i in range(l.num_inputs) if l.get_input(i) is not None]
            if ty == 'CONSTANT':
                l.__class__ = trt.IConstantLayer                       # (get_layer returns the base class)
                w = l.weights
                a = np.asarray(w.numpy() if hasattr(w, 'numpy') else w)
                r[t.name] = float(np.abs(a.astype(np.float64)).max()) if a.size else 0.0
            elif t.name + '_0' in r:
                r[t.name] = r[t.name + '_0']
            elif src and src[0] in r and (ty in keep or (ty == 'ELEMENTWISE' and all(i in r for i in src) and t.name.startswith('(Unnamed'))):
                r[t.name] = r[src[0]]
            elif ty == 'CONCATENATION' and src and all(i in r for i in src):
                r[t.name] = max(r[i] for i in src)
            else:
                missing.append(t.name)
    print(f'INT8 ranges: {len(ranges)} from the file, {len(r) - len(ranges)} added for the parser\'s own tensors, none for {len(missing)}')
    return r


def range_file(ranges, version):
    """a calibration cache of this TensorRT version from {tensor: largest absolute value}"""
    s = ['TRT-%d%02d%02d-EntropyCalibration2' % tuple(int(x) for x in version.split('.')[:3])]
    s += ['%s: %s' % (k, struct.pack('!f', (v if v and v > 1e-30 else 1.27e-4) / 127.0).hex()) for k, v in ranges.items()]
    return ('\n'.join(s) + '\n').encode()


def free_stem_input(network, layers, trt):
    """an engine that starts behind the stem gets its first tensor in INT8 (the stem kernels write it). TensorRT's type inference would carry
    INT8 from there through the whole network, which attention layers refuse: behind the convolutions that read it the tensors are
    declared floating point again. Returns [(new name, name whose range it has)]"""
    typed = []
    for l in layers:
        if ltype(l) != 'CONVOLUTION' or not l.get_input(0).name.startswith(STEM_IN):
            continue
        t = l.get_output(0)
        was = t.name
        readers = [(m, j) for m in layers for j in range(m.num_inputs) if m.get_input(j) is not None and m.get_input(j).name == was]
        t.name = was + '_s8'
        c = network.add_cast(t, trt.float32)
        c.name = l.name + '_typed'
        c.get_output(0).name = was
        for m, j in readers:
            m.set_input(j, c.get_output(0))
        typed.append((was + '_s8', was))
    return typed


def check_stem(name, fast):
    """the .stm file (weights of the stem kernels) belongs to this graph, and its output scale is the one of the INT8 ranges"""
    import zlib
    if not os.path.exists(fast['stem']):
        stop(f'the graph starts behind the stem, but the weights of the stem kernels, {fast["stem"]}, are missing')
    blob = open(fast['stem'], 'rb').read()
    if name != STEM_IN + '%08x' % zlib.crc32(blob):
        stop(f'{fast["stem"]} (checksum {zlib.crc32(blob):08x}) does not belong to this graph, which asks for {name[len(STEM_IN):]}')
    scale = struct.unpack('<2f', blob[-8:])[1 if blob[4] == 1 else 0]        # version 1 ends with the stem's scale, version 2 with the stem's and the guide's
    want = read_ranges(fast['calib']).get(name, 0) / 127
    if not abs(scale - want) <= 1e-5 * scale:
        stop(f'{fast["stem"]} was made for the output scale {scale:.7g}, the INT8 ranges {fast["calib"]} give {want:.7g}: both must come from the same calibration')


def need(path, what):
    """a file the build cannot do without: a clear end before the work starts"""
    if not os.path.isfile(path) or not os.access(path, os.R_OK):
        stop(f'{what} {path} is missing or cannot be read: restore it from the repository (git checkout), or run scripts/download_models.py')


def stop(why):
    """an error that another attempt cannot change"""
    print('BUILD FAILED: ' + why, flush=True)
    raise SystemExit(4)


def build(onnx, out, precision='mixed', timing_cache=None, force=False, verbose=False, extra_fp16=(), scope='default', net='f7', columns=1.0, fast=None, calib=''):
    """fast (round 37): None = a standard engine; a dict = the fast engine's rules, with its files: calib, fp16_list, float_out_list, stem, ops_lib.
    calib: other INT8 ranges for a standard engine"""
    name = NETWORKS[net]['name']                         # round 35: the calibration ranges and pin lists of this network (`net`:
    #                                                      the TensorRT network object below is called `network`)
    if os.path.exists(out) and not force:
        if intact(out):
            print(f'{out} exists (use --force to rebuild)')
            return out
        print(f'{out} is not the file that {out}.json describes (another checksum): a new one is built')
    import tensorrt as trt
    t_start = time.time()
    need(onnx, 'the graph')
    if precision == 'mixed':
        need(fast['calib'] if fast is not None else calib or os.path.join(MODELS, name + '.calib.cache'), 'the file with the INT8 ranges')
        for k, e in (('fp16_list', '.fp16_layers.txt'), ('float_out_list', '.float_out_layers.txt')):
            need(fast[k] if fast is not None else os.path.join(MODELS, name + e), 'the list of layers')
    folder = os.path.dirname(os.path.abspath(out))
    if not os.access(folder, os.W_OK):
        stop(f'the folder {folder} cannot be written to')
    got = md5(onnx)
    want = NETWORKS[net].get('md5' + COLUMN_TAG.get(float(columns), ''))
    if fast is not None:
        want = manifest().get('md5', {}).get(FAST + '.onnx')
        ops_file, ops_version = load_ops(fast['ops_lib'])
        if ops_file is None:
            stop(ops_version)
        asks = graph_ops_version(onnx)
        print(f'kernel library {ops_file}, version {ops_version}')
        if asks and asks != [ops_version]:
            stop(f'{onnx} was made for the kernel version {", ".join(asks)}, the library has {ops_version}: the graph and the library must come from the same '
                 'state of the package (rebuild it: colcon build)')
    if want is None:
        print(f'note: no md5 on record for network "{net}" at {columns} x the column rate; {onnx} has {got}')
    elif got != want:
        print(f'WARNING: {onnx} has md5 {got}, expected {want}: not the released network "{net}"')
    log = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(log)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(onnx):
        for i in range(parser.num_errors):
            print('ONNX parse error:', parser.get_error(i))
        stop(f'TensorRT cannot read the graph {onnx} (errors above): the file is damaged, or it needs another kernel library')
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)       # convolutions with two zeros in every four consecutive inputs get the sparse kernels (no effect on others)
    config.builder_optimization_level = 3
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    tc0 = b''
    if timing_cache:
        tc0 = open(timing_cache, 'rb').read() if os.path.exists(timing_cache) else b''
        cache = config.create_timing_cache(tc0)
        if not config.set_timing_cache(cache, ignore_mismatch=False):
            timing_cache = None
    if fast is not None and fast.get('pairs', 4) != 4:     # the second look: the same graph for five pairs (nothing in it depends on their number)
        for i in range(network.num_inputs):
            t = network.get_input(i)
            t.shape = [t.shape[0] * fast['pairs'] // 4] + list(t.shape)[1:]
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    info = dict(tensorrt=trt.__version__, precision=precision, onnx_md5=got)
    keep = []                                            # objects TensorRT only holds weak references to
    typed = []
    if fast is not None:
        info.update(fast=True, kernels=ops_version)
        stem = [network.get_input(i).name for i in range(network.num_inputs) if network.get_input(i).name.startswith(STEM_IN)]
        if stem:
            check_stem(stem[0], fast)
        if precision == 'mixed' and stem:
            typed = free_stem_input(network, layers, trt)
            layers = [network.get_layer(i) for i in range(network.num_layers)]

    if precision == 'mixed':
        cache_file = fast['calib'] if fast is not None else calib or os.path.join(MODELS, name + '.calib.cache')
        blob = open(cache_file, 'rb').read()
        if fast is not None:
            ranges = read_ranges(cache_file)
            ranges.update({new: ranges[old] for new, old in typed if old in ranges})
            blob = range_file(fill_ranges(ranges, layers, trt), trt.__version__)
        head = open(cache_file, 'rb').readline().decode(errors='replace').strip()
        want = 'TRT-%d%02d%02d-' % tuple(int(x) for x in trt.__version__.split('.')[:3])
        if not head.startswith(want):
            print(f'WARNING: the INT8 ranges were made with {head.split("-")[1] if "-" in head else head}, this is TensorRT {trt.__version__}: '
                  'they may not apply. If the build fails or the depth looks wrong, use ' + ('network:=f8.' if fast else '--precision fp16.'))
        config.set_flag(trt.BuilderFlag.INT8)

        class Ranges(trt.IInt8EntropyCalibrator2):       # no calibration data: the shipped ranges only
            def __init__(self):
                trt.IInt8EntropyCalibrator2.__init__(self)

            def get_batch_size(self):
                return 4

            def get_batch(self, names):
                return None

            def read_calibration_cache(self):
                return blob

            def write_calibration_cache(self, cache):
                pass

        calib = Ranges(); keep.append(calib)
        config.int8_calibrator = calib
        floats = (trt.float32, trt.float16)
        nopin = [getattr(trt.LayerType, n) for n in ('CONSTANT', 'SHAPE', 'CAST', 'IDENTITY', 'FILL', 'ASSERTION', 'CONDITION', 'SIZE') if hasattr(trt.LayerType, n)]

        heads = head_nodes(layers) if fast is not None else ()     # these may use INT8 in the fast engine

        def name_group(name):
            if name.startswith('/'):
                p = name.split('/')
                if fast is not None:                      # every module of the graph may use INT8, only the lists' layers stay FP16
                    return p[1] if len(p) > 2 or p[1] in heads else 'top'
                return p[1] if len(p) > 2 and p[1] in GROUPS else 'top'
            return None

        def pinnable(l):
            if l.type in nopin:
                return False
            outs = [l.get_output(j) for j in range(l.num_outputs)]
            if not outs or any(o is None for o in outs):
                return False
            return all(o.dtype in floats and o.is_execution_tensor and not o.is_shape_tensor for o in outs)

        # the module every layer belongs to: from its ONNX name; layers the parser adds take the module of their consumers / producers
        prod, cons = {}, {}
        for i, l in enumerate(layers):
            for j in range(l.num_outputs):
                t = l.get_output(j)
                if t is not None:
                    prod[t.name] = i
            for j in range(l.num_inputs):
                t = l.get_input(j)
                if t is not None:
                    cons.setdefault(t.name, []).append(i)
        group = [name_group(l.name) for l in layers]
        for _ in range(50):
            changed = False
            for i, l in enumerate(layers):
                if group[i] is not None:
                    continue
                gs = [group[c] for j in range(l.num_outputs) if l.get_output(j) is not None for c in cons.get(l.get_output(j).name, []) if group[c] is not None]
                if not gs:
                    gs = [group[prod[l.get_input(j).name]] for j in range(l.num_inputs)
                          if l.get_input(j) is not None and l.get_input(j).name in prod and group[prod[l.get_input(j).name]] is not None]
                if gs:
                    group[i] = max(set(gs), key=gs.count); changed = True
            if not changed:
                break
        group = [g or 'top' for g in group]
        extra = lines(fast['fp16_list'] if fast is not None else os.path.join(MODELS, name + '.fp16_layers.txt')) | set(extra_fp16)
        fout = lines(fast['float_out_list'] if fast is not None else os.path.join(MODELS, name + '.float_out_layers.txt'))
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        n_pin = n_free = n_fout = 0
        for i, l in enumerate(layers):
            if (group[i] != 'top' if fast is not None else group[i] in INT8_SCOPES[scope]) and l.name not in extra:
                if l.name in fout and pinnable(l):
                    for j in range(l.num_outputs):
                        l.set_output_type(j, trt.float16)
                    n_fout += 1
                n_free += 1
                continue
            if not pinnable(l):
                continue
            l.precision = trt.float16
            for j in range(l.num_outputs):
                l.set_output_type(j, trt.float16)
            n_pin += 1
        missing = (extra | fout) - set(l.name for l in layers)
        print(f'mixed precision: {n_pin} layers pinned to FP16, {n_free} free to use INT8 ({n_fout} with an unquantised output)'
              + (f'; WARNING: {len(missing)} listed layer names are not in the network' if missing else ''))
        info.update(pinned=n_pin, free=n_free)
    elif precision != 'fp16':
        raise SystemExit('--precision must be mixed or fp16')

    for i in range(network.num_inputs):                  # the rectification kernel writes the input in HWC layout
        t = network.get_input(i)
        if fast is not None and t.name.startswith(STEM_IN) and precision == 'mixed':     # what the stem kernels write (INT8)
            t.dtype = trt.int8
            t.allowed_formats = 1 << int(trt.TensorFormat.CHW32)
            continue
        if fast is not None and t.dtype == trt.float32 and len(t.shape) == 4:    # (the fast graph has no casts: its input is declared as float32)
            t.dtype = trt.float16
        if t.dtype == trt.float16:
            t.allowed_formats = 1 << int(trt.TensorFormat.HWC8)
    if fast is not None:                                 # the logits as the last convolution leaves them (the direct stages read FP16 HWC8)
        for i in range(network.num_outputs):
            t = network.get_output(i)
            if t.name == 'output_logit':
                t.dtype = trt.float16
                t.allowed_formats = 1 << int(trt.TensorFormat.HWC8)
    print(f'building the {precision} engine with TensorRT {trt.__version__} (several minutes) ...', flush=True)
    done = None
    if timing_cache:                                      # round 36: the timing cache goes to disk every 30 s WHILE the build runs
        import threading                                  # (TensorRT updates it in place and releases the interpreter lock), so a
        done = threading.Event()                          # build that dies while timing an INT8 layout leaves its timings behind

        def keep():
            last = len(tc0)
            while not done.wait(30):
                try:
                    cur = bytes(config.get_timing_cache().serialize())
                    if len(cur) > last:
                        with open(timing_cache + '.live', 'wb') as f:
                            f.write(cur)
                        os.replace(timing_cache + '.live', timing_cache)
                        last = len(cur)
                except Exception:  # noqa: BLE001
                    pass
        keeper = threading.Thread(target=keep, daemon=True)
        keeper.start()
    plan = builder.build_serialized_network(network, config)
    if done is not None:
        done.set()
        keeper.join(timeout=10)
    if plan is None:
        hint = ''
        if timing_cache:                                  # round 36: keep what was timed before the failure, so that a retry
            try:                                          # (a new process) starts from there
                tc1 = bytes(config.get_timing_cache().serialize())
                if tc1 != tc0:
                    with open(timing_cache + '.tmp', 'wb') as f:
                        f.write(tc1)
                    os.replace(timing_cache + '.tmp', timing_cache)
                    hint = f'\ntiming cache kept: {len(tc0)} -> {len(tc1)} bytes ({timing_cache})'
            except Exception as ex:  # noqa: BLE001
                hint = f'\ntiming cache not kept: {ex!r}'[:200]
        if precision == 'mixed' and trt.__version__.startswith('10.3.'):
            hint += ('\nTensorRT 10.3 can crash while timing some INT8 layouts of this network when it has no timing cache (seen on an Orin NX). '
                    'On an Orin use the shipped engine (python3 scripts/download_models.py), or build with --precision fp16.')
        raise SystemExit('BUILD FAILED' + hint)
    plan = bytes(plan)
    with open(out + '.tmp', 'wb') as f:
        f.write(plan)
    os.replace(out + '.tmp', out)
    if timing_cache:
        try:
            tc1 = bytes(config.get_timing_cache().serialize())
            if tc1 != tc0:
                with open(timing_cache + '.tmp', 'wb') as f:
                    f.write(tc1)
                os.replace(timing_cache + '.tmp', timing_cache)
        except Exception as ex:  # noqa: BLE001
            print(f'note: the timing cache was not saved ({ex!r}): the engine is complete, but the next build will take longer')
    try:
        eng = trt.Runtime(log).deserialize_cuda_engine(plan)
        L = [l for l in json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))['Layers'] if isinstance(l, dict)]
        info.update(engine_layers=len(L), int8_outputs=sum(any('Int8' in str(o.get('Format/Datatype', '')) for o in l.get('Outputs', [])) for l in L),
                    io={eng.get_tensor_name(i): [list(eng.get_tensor_shape(eng.get_tensor_name(i))), str(eng.get_tensor_dtype(eng.get_tensor_name(i)))]
                        for i in range(eng.num_io_tensors)})
    except Exception as ex:  # noqa: BLE001
        info['inspect_error'] = repr(ex)[:200]
    info.update(scope=scope, network=fast['network'] if fast is not None else net)
    info.update(seconds=round(time.time() - t_start), megabytes=round(len(plan) / 2**20, 1), built=time.strftime('%Y-%m-%d %H:%M:%S'))
    info['md5'] = hashlib.md5(plan).hexdigest()          # the node compares the engine with it at every start
    write_json(out + '.json', info)
    print(f'wrote {out} ({info["megabytes"]} MiB) in {info["seconds"]} s' + (f'; {info.get("int8_outputs")} of {info.get("engine_layers")} layers in INT8' if 'engine_layers' in info else ''))
    return out


def attempt(args):
    """One build in a new process; its exit code. The output is passed on line by line, without the errors TensorRT prints when an intermediate save
    of the timing cache (every 30 s, for the case that the build dies) meets it at work: that save is left out, and the one at the end is complete."""
    import subprocess
    p = subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__)] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    for line in p.stdout:
        if not ('[TRT] [E]' in line and ('ITimingCache::serialize' in line or 'archiveRecorder.cpp' in line)):
            print(line, end='', flush=True)
    return p.wait()


def main(argv=None):
    global FAST
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--network', choices=tuple(NETWORKS) + tuple(FASTS), default=None,
                    help='which network: f8 (trained with real pictures too; the default of this script), f7 (synthetic pictures only), f9 or f10 (the newest ones, the fast engines: they need libdepth_engine_ops.so, i.e. the built package)')
    ap.add_argument('--onnx', default='', help='default: models/<network name>.onnx')
    ap.add_argument('--scope', choices=tuple(INT8_SCOPES), default='default', help='INT8 scope: default (f7 / refine) or t6s (refine4)')
    ap.add_argument('--columns', type=float, choices=(1.0, 1.5, 2.0), default=None,
                    help='the column rate of the engine (the node\'s columns setting): 2 = models/<network name>_c20.onnx -> models/<engine name>_c20.plan. '
                         'Default: 2 for network f8 with --scope default, else 1 (f7 has no weights for finer columns; refinement 4 runs at 1)')
    ap.add_argument('--out', default='', help='default: the engine file of the network, scope and column rate in models/ (f8: f8_b224_s2d_c20.plan)')
    ap.add_argument('--precision', choices=('mixed', 'fp16'), default='mixed', help='for f8 and f7 (networks f9 and f10 have one form only, with 8-bit numbers)')
    ap.add_argument('--timing-cache', default=os.path.join(MODELS, NAME + '.timing.cache'), help="'' = none")
    ap.add_argument('--fast', action='store_true', help='the same as --network f9')
    ap.add_argument('--second-look', action='store_true', help='with network f9: the engine for five pairs per run, for the node parameter second_look (docs/how_it_works.md)')
    ap.add_argument('--ops-lib', default='', help='with networks f9 and f10: the kernel library (default: found as described above)')
    ap.add_argument('--calib', default='', help='the INT8 ranges (default: models/<f9 | f10>_b224_s2d_c20_ops.calib.cache with networks f9 and f10, else the ones of the network)')
    ap.add_argument('--fp16-list', default='', help='with networks f9 and f10: the layers kept in FP16 (default: models/..._ops.fp16_layers.txt)')
    ap.add_argument('--float-out-list', default='', help='with networks f9 and f10: the INT8 layers with a floating-point output (default: models/..._ops.float_out_layers.txt)')
    ap.add_argument('--stem', default='', help='with networks f9 and f10: the weights of the stem kernels, only checked here (default: models/..._ops.stm)')
    ap.add_argument('--force', action='store_true', help='rebuild even if the engine exists')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--extra-fp16', default='', help='comma-separated layer names to keep in FP16 in addition (mixed precision)')
    ap.add_argument('--attempts', type=int, default=0,
                    help='build attempts, each in a new process (default: 3 in mixed precision with a timing cache, else one; 1 = build in this process). '
                         'TensorRT can crash late in a first mixed build of new tensor shapes; the failed attempt leaves its timing cache and the next one finishes')
    a = ap.parse_args(argv)
    if a.fast and a.network not in (None, 'f9'):
        ap.error(f'--fast is another name for --network f9, not for {a.network}')
    which = a.network if a.network in FASTS else 'f9' if a.fast else None
    if which and a.precision != 'mixed':
        print(f'note: network {which} has one form only, with 8-bit numbers: --precision {a.precision} is not used for it')
        a.precision = 'mixed'
    own_process = a.attempts != 1
    if a.attempts == 0:
        a.attempts = 3 if (a.precision == 'mixed' and a.timing_cache) else 1
    a.fast = which is not None
    a.network = DEFAULT_NET if a.network is None or a.fast else a.network
    if a.fast:
        FAST = FASTS[which]
        if a.scope != 'default' or a.columns not in (None, 2.0):
            ap.error(f'network {which} exists for columns 2 and the modes f7 and refine only')
        if a.second_look and which != 'f9':
            ap.error('--second-look goes with --network f9')
        a.columns = 2.0
        a.scope = 't6s'                                  # (its INT8 layers may be anywhere in the network)
        a.onnx = a.onnx or os.path.join(MODELS, FAST + '.onnx')
        a.out = a.out or os.path.join(MODELS, (FAST.replace('_ops', '_look_ops') if a.second_look else FAST) + '.plan')
    elif a.second_look:
        ap.error('--second-look goes with --network f9')
    if a.columns is None:
        a.columns = default_columns(a.network, a.scope)
    if a.columns != 1.0 and a.scope != 'default' and not a.fast:
        ap.error('--scope t6s (depth mode refine4) runs at the standard column rate: --columns 1')
    if a.columns != 1.0 and not a.onnx and ('md5' + COLUMN_TAG[a.columns]) not in NETWORKS[a.network]:
        ap.error(f'no released weights of network {a.network} for columns {a.columns:g} (f8 has them for 2): use --columns 1, or give the file with --onnx')
    a.onnx = a.onnx or os.path.join(MODELS, NETWORKS[a.network]['name'] + COLUMN_TAG.get(a.columns, '') + '.onnx')
    if not os.path.exists(a.onnx):
        raise SystemExit(f'{a.onnx} not found: run scripts/download_models.py')
    out = a.out or os.path.join(MODELS, engine_file(a.network, a.scope, a.columns))
    if own_process and not (os.path.exists(out) and not a.force and intact(out)):
        if a.fast and not find_ops(a.ops_lib):
            stop(f'the kernel library {a.ops_lib or OPS_LIB} was not found: build the package first (colcon build), or give the file with --ops-lib')
        args = list(sys.argv[1:] if argv is None else argv) + ['--attempts', '1']
        for i in range(1, a.attempts + 1):
            code = attempt(args)
            if code == 0 and os.path.exists(out):
                return
            if code == 4:                                # (see stop())
                raise SystemExit(4)
            print(f'build attempt {i} of {a.attempts} failed' + ('; next attempt with the timing cache it left' if i < a.attempts else ''), flush=True)
        raise SystemExit(f'BUILD FAILED in {a.attempts} attempt' + 's' * (a.attempts > 1))
    fast = None
    if a.fast:
        own = lambda given, ext: given or os.path.join(MODELS, FAST + ext)
        fast = dict(calib=own(a.calib, '.calib.cache'), fp16_list=own(a.fp16_list, '.fp16_layers.txt'), float_out_list=own(a.float_out_list, '.float_out_layers.txt'), stem=own(a.stem, '.stm'),
                    ops_lib=a.ops_lib, pairs=5 if a.second_look else 4, network=which)
    build(a.onnx, out, a.precision, a.timing_cache or None, a.force, a.verbose, [x for x in a.extra_fp16.split(',') if x], a.scope, a.network, a.columns, fast, a.calib)


if __name__ == '__main__':
    main()
