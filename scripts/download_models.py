#!/usr/bin/env python3
"""Make the depth network ready on this machine (the name is kept from the previous package: the swarm-nxt playbook calls it).

1. Checks the network files in models/ (they are part of the repository; a missing file is fetched from the GitHub release).
2. Provides the TensorRT engines if they do not exist yet:
     models/f10_b224_s2d_c20_ops.plan network f10 (network:=f10): the newest, a FAST engine, at twice the column rate with the package's own kernels.
                                     It needs the kernel library that `colcon build` makes: docs/engines.md
     models/f9_b224_s2d_c20_ops.plan network f9 (network:=f9, modes f7 and refine): the fast engine of 2026-12-23
     models/f9_b224_s2d_c20_look_ops.plan     f9 for five picture pairs (node parameter second_look, off by default); only where the package ships one
     models/f8_b224_s2d_c20.plan     network f8 at twice the column rate (modes f7, refine): what the node loads with network f8, and where f10 (the default) or f9 cannot run
     models/f8_b224_s2d.plan         f8 at the standard column rate (columns:=1: 25 clouds per second on an Orin NX at 612 MHz)
     models/f8_b224_s2d_t6s.plan     f8, depth mode refine4 (the round-27 "t6s" INT8 scope)
     models/f7_b224_s2d.plan, models/f7_b224_s2d_t6s.plan     the same for network f7 (network:=f7)
   - on a Jetson Orin with TensorRT 10.3 (JetPack 6.x): the engines shipped in models/ (built on an Orin NX; the engines the published
     accuracy and timing were measured with), after checking that they load;
   - otherwise: built for this GPU by scripts/build_engine.py (several minutes each).
   The engines of f9 and f10 can only be load-checked or built once the package is built: run this script before `colcon build` as always (it installs
   the shipped ones on an Orin), and once more afterwards to check them, or to build them on another machine.

    python3 scripts/download_models.py [--precision mixed|fp16] [--no-engine] [--build] [--engines default,t6s] [--networks f10,f9,f8,f7] [--columns 2]
    (--build: never use the shipped engines; --engines: which of the two scopes to provide, default both; --networks: for which
    networks, default all: f10 = the node's default, f9, f8 = the one that takes over where f10 or f9 cannot run, f7 = the first one, selected with the launch argument `network`;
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


def fast_loads(path, pairs=4):
    """the fast engine loads (its kernel library is loaded already) and has the size the node expects; pairs: 5 = f9's with the second look"""
    size = (176, 72, 128) if os.path.basename(path).startswith('f10_') else (64, 56, 128)      # what the last layer gives: per value and pixel, in cells of 8 x 8 pixels
    import tensorrt as trt
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(path, 'rb').read())
    return eng is not None and tuple(eng.get_tensor_shape('output_logit')) == (pairs,) + size


def install(shipped, plan, note):
    """a shipped engine becomes the installed one, with its checksum in <plan>.json (the node compares it at every start); both through a second file"""
    import shutil
    shutil.copyfile(shipped, plan + '.tmp')
    note['shipped_md5'] = BE.md5(shipped)
    if BE.md5(plan + '.tmp') != note['shipped_md5']:
        os.remove(plan + '.tmp')
        raise OSError(f'the copy of {shipped} is not the same as the file (disk full or defective?)')
    BE.write_json(plan + '.json', note)
    os.replace(plan + '.tmp', plan)


def provide_fast(net, build):
    """networks f9 and f10 = the fast engines (rounds 37 and 39). Never fatal: without them the node runs f8 (and says so)."""
    BE.FAST = BE.FASTS[net]
    try:
        try_fast(net, build)
    except Exception as ex:  # noqa: BLE001  (a full or read-only disk, a damaged file ...: the standard engines must be provided all the same)
        print(f'WARNING: the engine of network {net} could not be provided ({type(ex).__name__}: {ex}); with network:={net} the node runs f8 instead (about 15 clouds per second on an Orin NX at 612 MHz)')


def try_fast(net, build):
    """models/<BE.FAST>.plan"""
    import tensorrt as trt
    later = f'until then the node runs f8 instead with network:={net} (about 15 clouds per second on an Orin NX at 612 MHz)'
    m = BE.manifest()
    if not m:
        print(f'WARNING: models/{BE.FAST}.json is missing or damaged: no engine for network {net}. Restore it from the repository; {later}')
        return
    plan = os.path.join(BE.MODELS, BE.FAST + '.plan')
    note = plan + '.json'                                # what the installed engine is: written here for a shipped one, by build_engine.py for a built one
    ship = BE.FAST + '.orin_trt10.3.plan'
    graph = m['md5'].get(BE.FAST + '.onnx')
    sound = {}
    for f, want in m['md5'].items():
        p = os.path.join(BE.MODELS, f)
        sound[f] = os.path.exists(p) and BE.md5(p) == want
        if not sound[f]:
            print(f'WARNING: models/{f} is ' + ('not the released file' if os.path.exists(p) else 'missing')
                  + (f'; the node cannot run network {net} without it: restore it from the repository' if f.endswith(('.stm', '.aln')) else ''))
    lib, version = BE.load_ops()
    if lib and version != m['kernels']:                  # after an update of the package: the library of the last build is still there
        print(f'note: the kernel library {lib} is of another state of the package ({version}; the files in models/ belong to {m["kernels"]}): colcon build replaces it')
        lib, version = None, 'the kernel library is not built yet for this state of the package: build it (colcon build)'
    if os.path.exists(plan):
        have = BE.read_json(note)
        fits = have.get('kernels') == m['kernels'] and have.get('onnx_md5') == graph
        if 'shipped_md5' in have:
            fits = fits and have['shipped_md5'] == m['md5'].get(ship) == BE.md5(plan)
        elif 'md5' in have:
            fits = fits and have['md5'] == BE.md5(plan)
        if not fits:
            print(f'{plan} is damaged or belongs to another state of the package: it is replaced')
        elif lib and not fast_loads(plan):
            print(f'{plan} does not load here: it is replaced')
        else:
            print(f'{plan} exists' + (' and loads' if lib else ' (not load-checked: the package is not built yet; the node checks it at every start)'))
            return
        for f in (plan, note):                               # (the note of an engine that is gone must not be taken for the next one's)
            if os.path.exists(f):
                os.remove(f)
    if not build and sound.get(ship) and is_orin() and trt.__version__.startswith('10.3.'):
        if not lib or fast_loads(os.path.join(BE.MODELS, ship)):
            install(os.path.join(BE.MODELS, ship), plan, dict(kernels=m['kernels'], onnx_md5=graph))
            print(f'engine: {plan} = the shipped Orin engine ({ship})' + ('' if lib else '; not load-checked: its kernels come with colcon build (the node checks it at every start)'))
            return
        print(f'the shipped Orin engine {ship} does not load here: building one')
    if not all(ok for f, ok in sound.items() if f != ship):
        print(f'WARNING: the engine of network {net} cannot be built from damaged files; {later}')
        return
    if not lib:
        print(f'note: no engine for network {net} yet: {version}. Then run this script again; {later}')
        return
    try:
        BE.main(['--network', net, '--timing-cache', os.path.join(BE.MODELS, BE.NAME + '.timing.cache')])
    except SystemExit as ex:
        print((f'{ex}\n' if isinstance(ex.code, str) else '') + f'WARNING: the engine of network {net} was not built; {later}')


def provide_look():
    """the engine of the second look (five pairs per run; node parameter second_look, off by default). Only a shipped one is installed here: its first build
    on an Orin takes half an hour and more (build_engine.py --network f9 --second-look). Never fatal: without it the node says so and flies without the second look."""
    BE.FAST = BE.FASTS['f9']
    look = BE.FAST.replace('_ops', '_look_ops')
    plan, ship = os.path.join(BE.MODELS, look + '.plan'), look + '.orin_trt10.3.plan'
    try:
        import tensorrt as trt
        m = BE.manifest()
        if not m or ship not in m['md5']:                    # this state of the package has none (and its manifest is judged above)
            return
        src, graph = os.path.join(BE.MODELS, ship), m['md5'].get(BE.FAST + '.onnx')
        if os.path.exists(plan):
            have = BE.read_json(plan + '.json')
            if have.get('kernels') == m['kernels'] and have.get('onnx_md5') == graph and have.get('shipped_md5', have.get('md5')) == BE.md5(plan):
                print(f'{plan} exists')
                return
            print(f'{plan} is damaged or belongs to another state of the package: it is replaced')
            for f in (plan, plan + '.json'):
                if os.path.exists(f):
                    os.remove(f)
        how = 'only for second_look: true; python3 scripts/build_engine.py --network f9 --second-look makes one'
        if not is_orin() or not trt.__version__.startswith('10.3.') or not os.path.exists(src) or BE.md5(src) != m['md5'][ship]:
            print(f'note: no engine for the second look: the shipped one ({ship}) is not for this computer or not the released file ({how})')
            return
        lib, version = BE.load_ops()
        if lib and version == m['kernels'] and not fast_loads(src, 5):
            print(f'WARNING: the shipped engine {ship} does not load here: no engine for the second look ({how})')
            return
        install(src, plan, dict(kernels=m['kernels'], onnx_md5=graph))
        print(f'engine: {plan} = the shipped Orin engine for the second look ({ship})')
    except Exception as ex:  # noqa: BLE001
        print(f'WARNING: the engine for the second look could not be provided ({type(ex).__name__}: {ex}): the node flies without the second look')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--precision', choices=('mixed', 'fp16'), default='mixed', help='for f8 and f7, where an engine has to be built (f9 and f10 have one form only)')
    ap.add_argument('--no-engine', action='store_true', help='only check / fetch the files')
    ap.add_argument('--build', action='store_true', help='build the engines even where the shipped ones would fit')
    ap.add_argument('--engines', default='default,t6s', help='comma-separated scopes: default (f7, refine), t6s (refine4)')
    ap.add_argument('--no-fast', action='store_true', help='leave out networks f9 and f10')
    ap.add_argument('--networks', default=','.join(tuple(BE.FASTS) + tuple(BE.NETWORKS)), help='comma-separated: f10 (the default network of the node), f9, f8 (it takes over where f10 or f9 cannot run), f7')
    ap.add_argument('--columns', default='2', help="comma-separated column rates whose engines are provided as well (scope default): 2 = the node's default with network f8; '' = none")
    a = ap.parse_args()
    nets = [x for x in a.networks.split(',') if x]
    fast = [x for x in nets if x in BE.FASTS and not a.no_fast]      # (their files are listed in models/<BE.FAST>.json, not in BE.NETWORKS)
    nets = [x for x in nets if x not in BE.FASTS]
    for net in nets:
        if net not in BE.NETWORKS:
            raise SystemExit(f'--networks: unknown network {net} (f10, f9, {", ".join(BE.NETWORKS)})')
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
            if name.startswith(BE.NETWORKS[BE.DEFAULT_NET]['name']):   # the network that takes over must be there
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
        print('The tensorrt Python module is not installed here: NO ENGINE WAS INSTALLED. Install the module (it comes with JetPack), then run\n'
              '    python3 scripts/download_models.py')
        return
    import tensorrt as trt
    scopes = [x for x in a.engines.split(',') if x]
    for sc in scopes:
        if sc not in BE.INT8_SCOPES:
            raise SystemExit(f'--engines: unknown scope {sc} (default, t6s)')
    cols = [float(x) for x in a.columns.split(',') if x]
    for c in cols:
        if c not in BE.COLUMN_TAG:
            raise SystemExit(f'--columns: {c} is not a column setting (1.5, 2)')
    # f10 and f9, then the finer-column engines (f8 at 2 = what takes over where f10 or f9 cannot run), for the networks that have weights of that view; then the rest
    if 'default' in scopes:
        for net in fast:
            provide_fast(net, a.build)
        if 'f9' in fast and not a.build:
            provide_look()
    has = lambda n, c: ('md5' + BE.COLUMN_TAG[c]) in BE.NETWORKS[n]
    for c in cols if nets else []:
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
        if os.path.exists(plan) and BE.intact(plan):
            print(f'{plan} exists (delete it, or run scripts/build_engine.py --network {net} --scope {sc} --columns {col:g} --force, to make a new one)')
            continue
        if os.path.exists(plan):                         # the node refuses it as well
            print(f'{plan} is not the file that {plan}.json describes (another checksum): it is replaced')
            os.remove(plan)
            os.remove(plan + '.json')
        shipped = os.path.join(BE.MODELS, BE.shipped_file(net, sc, col))
        if not a.build and a.precision == 'mixed' and os.path.exists(shipped) and is_orin() and trt.__version__.startswith('10.3.'):
            if engine_loads(shipped, {1.5: 192, 2.0: 256}.get(col, 144)):
                install(shipped, plan, {})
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
