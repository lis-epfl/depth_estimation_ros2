#!/usr/bin/env python3
"""Build the TensorRT engine of the F7 depth network on THIS machine (engines are specific to the GPU model and the TensorRT version).

    python3 scripts/build_engine.py                 # models/f7_b224_s2d.onnx -> models/f7_b224_s2d.plan (depth modes f7, refine)
    python3 scripts/build_engine.py --scope t6s     # -> models/f7_b224_s2d_t6s.plan (depth mode refine4)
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


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def lines(path):
    return set(x.strip() for x in open(path).read().splitlines() if x.strip())


def build(onnx, out, precision='mixed', timing_cache=None, force=False, verbose=False, extra_fp16=(), scope='default'):
    if os.path.exists(out) and not force:
        print(f'{out} exists (use --force to rebuild)')
        return out
    import tensorrt as trt
    t_start = time.time()
    got = md5(onnx)
    if got != ONNX_MD5:
        print(f'WARNING: {onnx} has md5 {got}, expected {ONNX_MD5}: not the released F7 network')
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
        cache_file = os.path.join(MODELS, NAME + '.calib.cache')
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
        extra = lines(os.path.join(MODELS, NAME + '.fp16_layers.txt')) | set(extra_fp16)
        fout = lines(os.path.join(MODELS, NAME + '.float_out_layers.txt'))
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
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        hint = ''
        if precision == 'mixed' and trt.__version__.startswith('10.3.'):
            hint = ('\nTensorRT 10.3 can crash while timing some INT8 layouts of this network when it has no timing cache (seen on an Orin NX). '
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
    info.update(scope=scope)
    info.update(seconds=round(time.time() - t_start), megabytes=round(len(plan) / 2**20, 1), built=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(info, open(out + '.json', 'w'), indent=1)
    print(f'wrote {out} ({info["megabytes"]} MiB) in {info["seconds"]} s' + (f'; {info.get("int8_outputs")} of {info.get("engine_layers")} layers in INT8' if 'engine_layers' in info else ''))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--onnx', default=os.path.join(MODELS, NAME + '.onnx'))
    ap.add_argument('--scope', choices=tuple(INT8_SCOPES), default='default', help='INT8 scope: default (f7 / refine) or t6s (refine4)')
    ap.add_argument('--out', default='', help='default: models/f7_b224_s2d.plan (scope default) or models/f7_b224_s2d_t6s.plan (t6s)')
    ap.add_argument('--precision', choices=('mixed', 'fp16'), default='mixed')
    ap.add_argument('--timing-cache', default=os.path.join(MODELS, NAME + '.timing.cache'), help="'' = none")
    ap.add_argument('--force', action='store_true', help='rebuild even if the engine exists')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--extra-fp16', default='', help='comma-separated layer names to keep in FP16 in addition (mixed precision)')
    a = ap.parse_args(argv)
    if not os.path.exists(a.onnx):
        raise SystemExit(f'{a.onnx} not found: run scripts/download_models.py')
    build(a.onnx, a.out or os.path.join(MODELS, ENGINE_FILE[a.scope]), a.precision, a.timing_cache or None, a.force, a.verbose,
          [x for x in a.extra_fp16.split(',') if x], a.scope)


if __name__ == '__main__':
    main()
