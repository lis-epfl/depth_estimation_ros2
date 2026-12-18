#!/usr/bin/env python3
"""Make the depth network ready on this machine (the name is kept from the previous package: the swarm-nxt playbook calls it).

1. Checks the network files in models/ (they are part of the repository; a missing file is fetched from the GitHub release).
2. Provides the TensorRT engines if they do not exist yet: models/f7_b224_s2d.plan (depth modes f7 and refine) and
   models/f7_b224_s2d_t6s.plan (depth mode refine4: the round-27 "t6s" INT8 scope, 1.3 ms faster):
   - on a Jetson Orin with TensorRT 10.3 (JetPack 6.x): the engines shipped in models/ (built on an Orin NX; the engines the published
     accuracy and timing were measured with), after checking that they load;
   - otherwise: built for this GPU by scripts/build_engine.py (several minutes each).

    python3 scripts/download_models.py [--precision mixed|fp16] [--no-engine] [--build] [--engines default,t6s]
    (--build: never use the shipped engines; --engines: which of the two to provide, default both)"""
import argparse
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_engine as BE  # noqa: E402

VERSION = 'v2.0.0'
BASE_URL = f'https://github.com/lis-epfl/depth_estimation_ros2/releases/download/{VERSION}/'
FILES = [BE.NAME + '.onnx', BE.NAME + '.calib.cache', BE.NAME + '.fp16_layers.txt', BE.NAME + '.float_out_layers.txt']
SHIPPED = BE.SHIPPED_FILE['default']                     # prebuilt for Jetson Orin (sm_87) + TensorRT 10.3 (both scopes: BE.SHIPPED_FILE)


def is_orin():
    try:
        return 'orin' in open('/proc/device-tree/model').read().lower()
    except OSError:
        return False


def engine_loads(path):
    import tensorrt as trt
    rt = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    eng = rt.deserialize_cuda_engine(open(path, 'rb').read())
    return eng is not None and eng.get_tensor_shape('input_lr') == (8, 48, 112, 144)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--precision', choices=('mixed', 'fp16'), default='mixed')
    ap.add_argument('--no-engine', action='store_true', help='only check / fetch the files')
    ap.add_argument('--build', action='store_true', help='build the engines even where the shipped ones would fit')
    ap.add_argument('--engines', default='default,t6s', help='comma-separated scopes: default (f7, refine), t6s (refine4)')
    a = ap.parse_args()
    os.makedirs(BE.MODELS, exist_ok=True)
    for name in FILES:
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
            raise SystemExit(f'cannot fetch {name}: {ex}')
    onnx = os.path.join(BE.MODELS, FILES[0])
    if BE.md5(onnx) != BE.ONNX_MD5:
        print(f'WARNING: {onnx} is not the released F7 network (md5 differs)')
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
    for sc in scopes:
        plan = os.path.join(BE.MODELS, BE.ENGINE_FILE[sc])
        if os.path.exists(plan):
            print(f'{plan} exists (delete it, or run scripts/build_engine.py --scope {sc} --force, to make a new one)')
            continue
        shipped = os.path.join(BE.MODELS, BE.SHIPPED_FILE[sc])
        if not a.build and a.precision == 'mixed' and os.path.exists(shipped) and is_orin() and trt.__version__.startswith('10.3.'):
            if engine_loads(shipped):
                shutil.copyfile(shipped, plan + '.tmp'); os.replace(plan + '.tmp', plan)
                print(f'engine: {plan} = the shipped Orin engine ({BE.SHIPPED_FILE[sc]})')
                continue
            print(f'the shipped Orin engine {BE.SHIPPED_FILE[sc]} does not load here: building one')
        try:
            BE.build(onnx, plan, a.precision, os.path.join(BE.MODELS, BE.NAME + '.timing.cache'), scope=sc)
        except SystemExit as ex:
            if a.precision != 'mixed':
                raise
            print(f'{ex}\nThe mixed-precision build failed: building an FP16 engine instead (slower: about 45 ms per set on an Orin NX).')
            BE.build(onnx, plan, 'fp16', os.path.join(BE.MODELS, BE.NAME + '.timing.cache'), force=True, scope=sc)

if __name__ == '__main__':
    main()
