# Engines

An *engine* is the network compiled by TensorRT for one GPU model and one TensorRT version. The repository holds ready engines for the Orin NX with TensorRT 10.3
(`models/*.orin_trt10.3.plan`). `scripts/download_models.py` installs them (as `models/*.plan`); it downloads nothing unless a file of the repository is missing. On any other
computer it builds engines, which takes several minutes to half an hour each, once.

| File in `models/` | Used for |
|---|---|
| `f8_b224_s2d_c20.plan` | network `f8`: a standard engine at `columns` 2, modes `f7` and `refine`. It takes over when `f10` or `f9` cannot run |
| `f10_b224_s2d_c20_ops.plan` | network [`f10`](f10.md): a fast engine too, for pictures of 576 rows; its last stage has a file of its own (`.aln`) |
| `f9_b224_s2d_c20_ops.plan` | network `f9`: **the fast engine**, at `columns` 2, modes `f7` and `refine` |
| `f9_b224_s2d_c20_look_ops.plan` | `f9` with the option [`second_look`](how_it_works.md#the-second-look), off by default |
| `f8_b224_s2d.plan`, `f7_b224_s2d.plan` | `columns:=1`; `network:=f7` |
| `f8_b224_s2d_t6s.plan`, `f7_b224_s2d_t6s.plan` | `depth_mode:=refine4` |

Beside each engine lie the files it was built from: the network (`.onnx`), its number ranges (`.calib.cache`) and lists of layers (`.fp16_layers.txt`, `.float_out_layers.txt`); for the fast engine
also the weights of its first layers (`.stm`) and the checksums (`.json`).

## The fast engine: network f9

(`f10` runs on the same kernels, and all checks below hold for it too.)

It computes the same network architecture with own CUDA kernels (`engine_ops/`, built with the package as `libdepth_engine_ops.so`), in 8-bit numbers throughout, and with a small extra stage that checks
the result. Its weights were trained further with the 8-bit rounding in the loop. Where two of every four weights of a layer are zero, the kernels leave them out; the network file decides that, there is nothing to set. 26 such layers save 3.0 ms per set. One set takes 23.9 ms instead of 66.8 ms with `f8` on the standard engine. The two do not give the same
numbers pixel by pixel; on average `f9` is more accurate ([performance.md](performance.md)).

`f9` exists in this form only: `columns` 2, mode `f7` or `refine`. With `columns:=1`, `depth_mode:=refine4`, `refine_model2`, `protect_model`, a `disp_offset` or
`gpu_preprocessing: false` it cannot run: the log says so, and `f8` takes over. The pictures need a width that can be divided by 8, and width x height by 128
(1280 x 800 and 640 x 400 fit).

### Checks at every start

`f9` has to pass them before the first cloud. If one fails, `f8` takes over (`fast_engine:=auto`, the default) or the node stops (`true`).

- Kernels, graph and engine carry the same version text (`engine_ops/ops_version.h`).
- The checksums of the engine and the weight files agree with the `.json` files beside them.
- **Self-test, part 1:** four made-up picture pairs with a known shift. In each of eight regions 90 % of the results must be right and 70 % trusted.
- **Self-test, part 2:** the node draws what the four cameras of this drone would see in a made-up room and sends these pictures the whole way to the points. In every camera's window 90 % of the points must lie within 2 % of
  the true distance.

Both parts take about 0.3 s. **They cannot find a wrong calibration or cameras in the wrong order**, because they draw their pictures with the same calibration. The [calibration alarm](calibration_and_masks.md#the-calibration-alarm) does that, with the pictures of the flight.

In flight: numbers that are not finite never reach the cloud. If the engine returns any, the whole set gives no cloud and the log says `THE NETWORK'S OUTPUT IS BROKEN`.

## If f9 cannot run

The log line `NETWORK f9 CANNOT RUN: <reason>` comes once and is repeated every minute in short form. The node goes on with `f8` on its standard engine: about 15 clouds per second, and less accurate. The other settings
stay those of `f9` (cloud rule, body mask, covered cameras). Repair it before you fly, or go back to `network:=f8`.

| Reason in the line | What to do |
|---|---|
| the kernel library ... is missing / cannot be loaded / is damaged | build the package again on this computer (`colcon build`) |
| cannot open ... `_ops.plan`, TensorRT could not load ... | `python3 scripts/download_models.py`; then, if it stays, `python3 scripts/build_engine.py --network f9 --force` |
| it exists for columns 2 and the modes f7 and refine only | take `columns` and `depth_mode` out of the settings |
| ... is damaged or not the file its .json describes | restore the file from the repository (`git checkout`), an engine with `python3 scripts/download_models.py` |
| no texture for camera images of ... | the picture size does not fit (see above) |
| the self-test failed: ... cam2 ... | check the body mask and the calibration of that camera first; else build both the package and the engine again. If it stays: `network:=f8`, and report it |

## Building engines

```bash
python3 scripts/build_engine.py --force                        # f8 with its default settings
python3 scripts/build_engine.py --columns 1 --force            # f8 for columns:=1;  --scope t6s for refine4;  --network f7
python3 scripts/build_engine.py --network f9 --force           # f9; build the package first (its kernels are needed)
python3 scripts/build_engine.py --network f9 --second-look     # f9 for the option second_look
```

- **Desktop GPU:** add `--precision fp16` for `f8` and `f7` (`f9` has one form only, with 8-bit numbers, and is built the same way everywhere). Tested on one desktop GPU with TensorRT 10.9. The package itself is built like this on Ubuntu 22.04, whose own CMake and `nvcc` are too old for new graphics cards (120 = RTX 50, 89 = RTX 40, 86 = RTX 30; after a failed try delete `build/depth_estimation_ros2`):

  ```bash
  CUDACXX=/usr/local/cuda/bin/nvcc colcon build --symlink-install --packages-select depth_estimation_ros2 \
      --cmake-args -DTENSORRT_ROOT=<folder with include/ and lib/> -DCMAKE_CUDA_ARCHITECTURES=120
  ```
- The first build on a computer measures every variant of every layer and is slow (more than 25 minutes for `f9` on a desktop GPU). The measurements are kept (`models/*.timing.cache`); later builds take one to
  three minutes.
- **On the Orin with TensorRT 10.3** a new 8-bit build of a standard engine can crash inside TensorRT. The script tries again with the measurements it kept; if that fails too, `download_models.py` builds a slower FP16 engine.
  With the shipped engines no build is needed.
- **After a JetPack update** delete `models/*.plan` *except* the files with `orin_trt` in their name, and run `python3 scripts/download_models.py` again.
- **After a change of the kernels** give `engine_ops/ops_version.h` a new text, write the same text into the attribute `plugin_version` of the graph's plugin nodes, then build the package and the engine again.
- `-DBUILD_ENGINE_OPS=OFF` builds the package without the kernels of `f9`.

## f8 with wider number ranges

The 8-bit ranges of the engine of `f8` cut off large values, which belong to near objects: on real recordings about 1.2 % of the pixels nearer than 2 m were read clearly behind the surface, 0.3 % with the ranges in
`models/f8_b224_s2d_c20.near.calib.cache`. They are not installed because `f8` is meant to stay the version of 2026-12-21, exactly. To use them:

```bash
python3 scripts/build_engine.py --network f8 --columns 2 --calib models/f8_b224_s2d_c20.near.calib.cache --force
```
