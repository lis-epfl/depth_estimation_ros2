#!/usr/bin/env python3
"""Build a TensorRT engine of the depth network on THIS machine (engines are specific to the GPU model and the TensorRT version).

    python3 scripts/build_engine.py                 # the default configuration: network f8 at twice the column rate,
                                                    # models/f8_b224_s2d_c20.onnx -> models/f8_b224_s2d_c20.plan (depth modes f7, refine)
    python3 scripts/build_engine.py --columns 1     # f8 at the standard column rate: models/f8_b224_s2d.onnx -> models/f8_b224_s2d.plan
    python3 scripts/build_engine.py --scope t6s     # -> models/f8_b224_s2d_t6s.plan (depth mode refine4, standard column rate)
    python3 scripts/build_engine.py --network f7 [--scope t6s]     # the first network: models/f7_b224_s2d.onnx -> models/f7_b224_s2d[_t6s].plan
    python3 scripts/build_engine.py --precision fp16 --force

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
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(os.path.dirname(HERE), 'models')
NAME = 'f7_b224_s2d'
GROUPS = ('cnn_backbone', 'feat_pyramid', 'transformer', 'feat_fusion_layer', 'ctx_feat', 'disp_init', 'refiner', 'up_head')
# groups whose layers may run in INT8 (mixed precision), per engine scope: "default" = the engine of the f7 / refine modes (stem and
# transformer FP16); "t6s" (round 27) = every group, the FP16 pins of *.fp16_layers.txt still apply: 1.3 ms faster on an Orin NX at
# 612 MHz, the engine of depth mode refine4 (models/f7_b224_s2d_t6s.plan)
INT8_SCOPES = {'default': ('feat_pyramid', 'feat_fusion_layer', 'ctx_feat', 'disp_init', 'refiner', 'up_head'),
               't6s': ('cnn_backbone', 'feat_pyramid', 'transformer', 'feat_fusion_layer', 'ctx_feat', 'disp_init', 'refiner', 'up_head')}
ENGINE_FILE = {'default': NAME + '.plan', 't6s': NAME + '_t6s.plan'}                     # in models/, what the node loads per scope
SHIPPED_FILE = {'default': NAME + '.orin_trt10.3.plan', 't6s': NAME + '_t6s.orin_trt10.3.plan'}   # prebuilt for Jetson Orin + TensorRT 10.3
ONNX_MD5 = '2358b2aa2750a3b30694cee436c57e1f'
# Round 35: two sets of weights of the same architecture (launch argument / ROS parameter `network`). NAME, ENGINE_FILE, SHIPPED_FILE
# and ONNX_MD5 above are those of "f7". The pinned-layer lists are the same for both; the timing cache is shared (same layers).
NETWORKS = {'f7': dict(name=NAME, md5=ONNX_MD5, what='F7, round 19 weights (synthetic training only; the fleet network until 2026-12-21)'),
            'f8': dict(name='f8_b224_s2d', md5='a1e0272c9418eb4ba12023107ec3c13c', md5_c20='383a5771f0095c56fbf0ea2e27e2b213',
                       what='F8 = the F7 architecture trained with real images (round 35); the default network')}
DEFAULT_NET = 'f8'                                   # the launch files' default (network:=f8) since 2026-12-21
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


def build(onnx, out, precision='mixed', timing_cache=None, force=False, verbose=False, extra_fp16=(), scope='default', net='f7', columns=1.0):
    name = NETWORKS[net]['name']                         # round 35: the calibration ranges and pin lists of this network (`net`:
    #                                                      the TensorRT network object below is called `network`)
    if os.path.exists(out) and not force:
        print(f'{out} exists (use --force to rebuild)')
        return out
    import tensorrt as trt
    t_start = time.time()
    got = md5(onnx)
    want = NETWORKS[net].get('md5' + COLUMN_TAG.get(float(columns), ''))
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
        raise SystemExit(2)
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 3
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    tc0 = b''
    if timing_cache:
        tc0 = open(timing_cache, 'rb').read() if os.path.exists(timing_cache) else b''
        cache = config.create_timing_cache(tc0)
        if not config.set_timing_cache(cache, ignore_mismatch=False):
            timing_cache = None
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    info = dict(tensorrt=trt.__version__, precision=precision, onnx_md5=got)
    keep = []                                            # objects TensorRT only holds weak references to

    if precision == 'mixed':
        cache_file = os.path.join(MODELS, name + '.calib.cache')
        head = open(cache_file, 'rb').readline().decode(errors='replace').strip()
        want = 'TRT-%d%02d%02d-' % tuple(int(x) for x in trt.__version__.split('.')[:3])
        if not head.startswith(want):
            print(f'WARNING: the INT8 ranges were made with {head.split("-")[1] if "-" in head else head}, this is TensorRT {trt.__version__}: '
                  'they may not apply. If the build fails or the depth looks wrong, use --precision fp16.')
        config.set_flag(trt.BuilderFlag.INT8)

        class Ranges(trt.IInt8EntropyCalibrator2):       # no calibration data: the shipped ranges only
            def __init__(self):
                trt.IInt8EntropyCalibrator2.__init__(self)

            def get_batch_size(self):
                return 4

            def get_batch(self, names):
                return None

            def read_calibration_cache(self):
                return open(cache_file, 'rb').read()

            def write_calibration_cache(self, cache):
                pass

        calib = Ranges(); keep.append(calib)
        config.int8_calibrator = calib
        floats = (trt.float32, trt.float16)
        nopin = [getattr(trt.LayerType, n) for n in ('CONSTANT', 'SHAPE', 'CAST', 'IDENTITY', 'FILL', 'ASSERTION', 'CONDITION', 'SIZE') if hasattr(trt.LayerType, n)]

        def name_group(name):
            if name.startswith('/'):
                p = name.split('/')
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
        extra = lines(os.path.join(MODELS, name + '.fp16_layers.txt')) | set(extra_fp16)
        fout = lines(os.path.join(MODELS, name + '.float_out_layers.txt'))
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        n_pin = n_free = n_fout = 0
        for i, l in enumerate(layers):
            if group[i] in INT8_SCOPES[scope] and l.name not in extra:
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
        if t.dtype == trt.float16:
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
        tc1 = bytes(config.get_timing_cache().serialize())
        if tc1 != tc0:
            with open(timing_cache + '.tmp', 'wb') as f:
                f.write(tc1)
            os.replace(timing_cache + '.tmp', timing_cache)
    try:
        eng = trt.Runtime(log).deserialize_cuda_engine(plan)
        L = [l for l in json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))['Layers'] if isinstance(l, dict)]
        info.update(engine_layers=len(L), int8_outputs=sum(any('Int8' in str(o.get('Format/Datatype', '')) for o in l.get('Outputs', [])) for l in L),
                    io={eng.get_tensor_name(i): [list(eng.get_tensor_shape(eng.get_tensor_name(i))), str(eng.get_tensor_dtype(eng.get_tensor_name(i)))]
                        for i in range(eng.num_io_tensors)})
    except Exception as ex:  # noqa: BLE001
        info['inspect_error'] = repr(ex)[:200]
    info.update(scope=scope, network=net)
    info.update(seconds=round(time.time() - t_start), megabytes=round(len(plan) / 2**20, 1), built=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(info, open(out + '.json', 'w'), indent=1)
    print(f'wrote {out} ({info["megabytes"]} MiB) in {info["seconds"]} s' + (f'; {info.get("int8_outputs")} of {info.get("engine_layers")} layers in INT8' if 'engine_layers' in info else ''))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--network', choices=tuple(NETWORKS), default=DEFAULT_NET, help='which weights: f8 (round 35, trained with real images; the default) or f7 (round 19, synthetic training only)')
    ap.add_argument('--onnx', default='', help='default: models/<network name>.onnx')
    ap.add_argument('--scope', choices=tuple(INT8_SCOPES), default='default', help='INT8 scope: default (f7 / refine) or t6s (refine4)')
    ap.add_argument('--columns', type=float, choices=(1.0, 1.5, 2.0), default=None,
                    help='the column rate of the engine (the node\'s columns setting): 2 = models/<network name>_c20.onnx -> models/<engine name>_c20.plan. '
                         'Default: 2 for network f8 with --scope default, else 1 (f7 has no weights for finer columns; refinement 4 runs at 1)')
    ap.add_argument('--out', default='', help='default: the engine file of the network, scope and column rate in models/ (f8: f8_b224_s2d_c20.plan)')
    ap.add_argument('--precision', choices=('mixed', 'fp16'), default='mixed')
    ap.add_argument('--timing-cache', default=os.path.join(MODELS, NAME + '.timing.cache'), help="'' = none")
    ap.add_argument('--force', action='store_true', help='rebuild even if the engine exists')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--extra-fp16', default='', help='comma-separated layer names to keep in FP16 in addition (mixed precision)')
    ap.add_argument('--attempts', type=int, default=0,
                    help='mixed precision with a timing cache: build attempts, each in a new process (default 3; 1 = build in this process). '
                         'TensorRT can crash late in a first mixed build of new tensor shapes; the failed attempt leaves its timing cache and the next one finishes')
    a = ap.parse_args(argv)
    if a.attempts == 0:
        a.attempts = 3 if (a.precision == 'mixed' and a.timing_cache) else 1
    if a.columns is None:
        a.columns = default_columns(a.network, a.scope)
    if a.columns != 1.0 and a.scope != 'default':
        ap.error('--scope t6s (depth mode refine4) runs at the standard column rate: --columns 1')
    if a.columns != 1.0 and not a.onnx and ('md5' + COLUMN_TAG[a.columns]) not in NETWORKS[a.network]:
        ap.error(f'no released weights of network {a.network} for columns {a.columns:g} (f8 has them for 2): use --columns 1, or give the file with --onnx')
    a.onnx = a.onnx or os.path.join(MODELS, NETWORKS[a.network]['name'] + COLUMN_TAG.get(a.columns, '') + '.onnx')
    if not os.path.exists(a.onnx):
        raise SystemExit(f'{a.onnx} not found: run scripts/download_models.py')
    out = a.out or os.path.join(MODELS, engine_file(a.network, a.scope, a.columns))
    if a.attempts > 1 and not (os.path.exists(out) and not a.force):
        import subprocess
        args = list(sys.argv[1:] if argv is None else argv) + ['--attempts', '1']
        for i in range(1, a.attempts + 1):
            if subprocess.call([sys.executable, os.path.abspath(__file__)] + args) == 0 and os.path.exists(out):
                return
            print(f'build attempt {i} of {a.attempts} failed' + ('; next attempt with the timing cache it left' if i < a.attempts else ''), flush=True)
        raise SystemExit(f'BUILD FAILED in {a.attempts} attempts')
    build(a.onnx, out, a.precision, a.timing_cache or None, a.force, a.verbose, [x for x in a.extra_fp16.split(',') if x], a.scope, a.network, a.columns)


if __name__ == '__main__':
    main()
