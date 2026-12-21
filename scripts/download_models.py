#!/usr/bin/env python3
"""Make the depth network ready on this machine (the name is kept from the previous package: the swarm-nxt playbook calls it).

1. Checks the network files in models/ (they are part of the repository; a missing file is fetched from the GitHub release).
2. Provides the TensorRT engines if they do not exist yet:
     models/f8_b224_s2d_c20.plan     network f8 at twice the column rate: the DEFAULT configuration of the launch files (modes f7, refine)
     models/f8_b224_s2d.plan         f8 at the standard column rate (columns:=1: 25 clouds per second on an Orin NX at 612 MHz)
     models/f8_b224_s2d_t6s.plan     f8, depth mode refine4 (the round-27 "t6s" INT8 scope)
     models/f7_b224_s2d.plan, models/f7_b224_s2d_t6s.plan     the same for network f7 (network:=f7)
   - on a Jetson Orin with TensorRT 10.3 (JetPack 6.x): the engines shipped in models/ (built on an Orin NX; the engines the published
     accuracy and timing were measured with), after checking that they load;
   - otherwise: built for this GPU by scripts/build_engine.py (several minutes each).

    python3 scripts/download_models.py [--precision mixed|fp16] [--no-engine] [--build] [--engines default,t6s] [--networks f7,f8] [--columns 2]
    (--build: never use the shipped engines; --engines: which of the two scopes to provide, default both; --networks: for which
    weights, default both: f8 = the default network, f7 = the first network, selected with the launch argument `network`;
    --columns: the finer-column engines to provide as well, for the networks that have weights of that view (f8 at 2, the default
    setting of the node; "" = none))"""
import argparse
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_engine as BE  # noqa: E402

VERSION = 'v2.0.0'
BASE_URL = f'https://github.com/lis-epfl/depth_estimation_ros2/releases/download/{VERSION}/'
EXTS = ('.onnx', '.calib.cache', '.fp16_layers.txt', '.float_out_layers.txt')      # per network (BE.NETWORKS); the prebuilt Orin
#                                                                                    engines (sm_87, TensorRT 10.3): BE.shipped_file


def is_orin():
    try:
        return 'orin' in open('/proc/device-tree/model').read().lower()
    except OSError:
        return False


def engine_loads(path, width=144):
    import tensorrt as trt
    rt = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    eng = rt.deserialize_cuda_engine(open(path, 'rb').read())
    return eng is not None and eng.get_tensor_shape('input_lr') == (8, 48, 112, width)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--precision', choices=('mixed', 'fp16'), default='mixed')
    ap.add_argument('--no-engine', action='store_true', help='only check / fetch the files')
    ap.add_argument('--build', action='store_true', help='build the engines even where the shipped ones would fit')
    ap.add_argument('--engines', default='default,t6s', help='comma-separated scopes: default (f7, refine), t6s (refine4)')
    ap.add_argument('--networks', default=','.join(BE.NETWORKS), help='comma-separated: f8 (the default network, round 35), f7 (round 19)')
    ap.add_argument('--columns', default='2', help="comma-separated column rates whose engines are provided as well (scope default): 2 = the node's default with network f8; '' = none")
    a = ap.parse_args()
    nets = [x for x in a.networks.split(',') if x]
    for net in nets:
        if net not in BE.NETWORKS:
            raise SystemExit(f'--networks: unknown network {net} ({", ".join(BE.NETWORKS)})')
    os.makedirs(BE.MODELS, exist_ok=True)
    for name in [BE.NETWORKS[net]['name'] + e for net in nets for e in EXTS]:
        if name.split('_')[0] not in nets:               # a network dropped below (its files are neither here nor in the release)
            continue
        dst = os.path.join(BE.MODELS, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(f' - {name}: present')
            continue
        print(f' - {name}: missing, fetching {BASE_URL + name}')
        try:
            urllib.request.urlretrieve(BASE_URL + name, dst + '.part')
            os.replace(dst + '.part', dst)
        except Exception as ex:  # noqa: BLE001
            if os.path.exists(dst + '.part'):
                os.remove(dst + '.part')
            if name.startswith(BE.NETWORKS[BE.DEFAULT_NET]['name']):   # the default network must be there
                raise SystemExit(f'cannot fetch {name}: {ex}')
            net_gone = name.split('_')[0]                # the other network's files are optional
            print(f'WARNING: cannot fetch {name} ({ex}): network {net_gone} is left out')
            nets.remove(net_gone)
    for net in nets:
        onnx = os.path.join(BE.MODELS, BE.NETWORKS[net]['name'] + '.onnx')
        if BE.md5(onnx) != BE.NETWORKS[net]['md5']:
            print(f'WARNING: {onnx} is not the released network "{net}" (md5 differs)')
    if a.no_engine:
        return
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        print('The tensorrt Python module is not installed here: the engine was NOT built. On the drone run\n'
              '    python3 scripts/build_engine.py')
        return
    import shutil
    import tensorrt as trt
    scopes = [x for x in a.engines.split(',') if x]
    for sc in scopes:
        if sc not in BE.INT8_SCOPES:
            raise SystemExit(f'--engines: unknown scope {sc} (default, t6s)')
    cols = [float(x) for x in a.columns.split(',') if x]
    for c in cols:
        if c not in BE.COLUMN_TAG:
            raise SystemExit(f'--columns: {c} is not a column setting (1.5, 2)')
    # the finer-column engines first (f8 at 2 = the node's default), for the networks that have weights of that view; then the rest
    has = lambda n, c: ('md5' + BE.COLUMN_TAG[c]) in BE.NETWORKS[n]
    for c in cols:
        if 'default' in scopes and not any(has(n, c) for n in nets):
            print(f'note: none of the networks {", ".join(nets)} has released weights for columns {c:g}: no engine provided for it')
    todo = ([(n, 'default', c) for n in nets for c in cols if has(n, c) and 'default' in scopes]
            + [(n, s, 1.0) for n in sorted(nets, key=lambda n: n != BE.DEFAULT_NET) for s in scopes])
    for net, sc, col in todo:
        ctag = BE.COLUMN_TAG.get(col, ''); what = f'columns {col:g}'
        onnx = os.path.join(BE.MODELS, BE.NETWORKS[net]['name'] + ctag + '.onnx')
        plan = os.path.join(BE.MODELS, BE.engine_file(net, sc, col))
        if ctag and not os.path.exists(onnx):   # the finer-columns file (fetched from the release if it is not here)
            try:
                urllib.request.urlretrieve(BASE_URL + os.path.basename(onnx), onnx + '.part')
                os.replace(onnx + '.part', onnx)
            except Exception as ex:  # noqa: BLE001
                if os.path.exists(onnx + '.part'):
                    os.remove(onnx + '.part')
                print(f'WARNING: {onnx} is neither here nor in the release ({ex}): no {what} engine for network {net}')
                continue
        if os.path.exists(plan):
            print(f'{plan} exists (delete it, or run scripts/build_engine.py --network {net} --scope {sc} --columns {col:g} --force, to make a new one)')
            continue
        shipped = os.path.join(BE.MODELS, BE.shipped_file(net, sc, col))
        if not a.build and a.precision == 'mixed' and os.path.exists(shipped) and is_orin() and trt.__version__.startswith('10.3.'):
            if engine_loads(shipped, {1.5: 192, 2.0: 256}.get(col, 144)):
                shutil.copyfile(shipped, plan + '.tmp'); os.replace(plan + '.tmp', plan)
                print(f'engine: {plan} = the shipped Orin engine ({BE.shipped_file(net, sc, col)})')
                continue
            print(f'the shipped Orin engine {BE.shipped_file(net, sc, col)} does not load here: building one')
        cache = os.path.join(BE.MODELS, BE.NAME + '.timing.cache')
        try:
            if a.precision == 'mixed':                   # round 36: through build_engine's own retries (new process per attempt, the
                BE.main(['--network', net, '--scope', sc, '--precision', 'mixed', '--timing-cache', cache, '--columns', f'{col:g}'])   # timing cache kept)
            else:
                BE.build(onnx, plan, a.precision, cache, scope=sc, net=net, columns=col)
        except SystemExit as ex:
            if a.precision != 'mixed':
                raise
            print(f'{ex}\nThe mixed-precision build failed: building an FP16 engine instead (slower: about 45 ms per set on an Orin NX).')
            BE.build(onnx, plan, 'fp16', cache, force=True, scope=sc, net=net, columns=col)

if __name__ == '__main__':
    main()
