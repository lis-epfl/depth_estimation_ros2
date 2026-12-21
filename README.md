# depth_estimation_ros2

Omnidirectional depth for the OmniNxt four-fisheye rig on a Jetson Orin NX.

The node takes the four fisheye images of the OAK FFC 4P driver and publishes a point cloud of everything around the drone in the
drone's body frame. It replaces the previous S2M2 / ONNX Runtime node of this package and keeps its ROS interface: same package,
executable, launch files, point-cloud topic and `get_camera_info` service, so `swarm-nxt` and the planner use it unchanged.

- **Network:** "F7", a compact stereo network distilled from S2M2 and trained for this rig. Four camera pairs are matched on spherical
  epipolar grids, the opposite directions are obtained by a 1-D warp, and the eight results are merged into one 120° × 120° window per
  camera (2.2 px/deg, centred 8° above the horizontal, just above the propeller guard). Two sets of weights ship: `f8` (the
  default, trained with real images as well) and `f7` (synthetic training only); see [Networks](#networks).
- **Default configuration** (since 2026-12-21): network `f8` at twice the column rate, with the safe cloud. It is the
  configuration that keeps a narrow, low-contrast obstacle in a map built from the cloud; see
  [Default configuration](#default-configuration).
- **Runtime:** one TensorRT engine and a small CUDA kernel library (rectification, head, warp, merge). No PyTorch, no ONNX Runtime,
  no PCL: the dependencies are JetPack (CUDA, TensorRT), OpenCV, yaml-cpp and ROS 2.
- **Speed on the Orin NX** (JetPack 6.2.1, GPU at 612 MHz), depth mode `refine`: the default configuration takes 66.8 ms of GPU
  time per four-camera set and publishes **15.0 clouds per second** from 25 Hz cameras, about 100 ms from the arrival of the images to
  the cloud. At the standard column rate (`columns:=1`) it is 38.4 ms per set and **25.0 clouds per second**, none skipped,
  53 ms. Details in [Performance](#performance).
- **Three depth modes** (launch argument `depth_mode`): `f7` (the network alone), `refine` (+ the refinement stage, the default)
  and `refine4` (+ refinement 4, at the standard column rate: 43.1 ms per set at 612 MHz, 29.8 ms at 918 MHz). See [Modes](#modes).
- **Accuracy** on synthetic benchmarks, network `f7` at the standard column rate (share of pixels whose range is off by more than
  10 %, lower is better; for `f8` and the finer columns see [Networks](#networks) and [Finer columns](#finer-columns)):

  | | TartanAir test | UnrealMVS test | OmniHouse held-out | Fleet lens model |
  |---|---|---|---|---|
  | F7 + refinement stage (mode `refine`, 25 Hz) | 3.97 | 2.55 | 1.12 | 0.74 |
  | F7 network alone | 4.47 | 2.73 | 1.10 | 0.77 |
  | S2M2-S, full resolution (≈ 1 s per set on the Orin NX) | 5.23 | 1.82 | 2.65 | 1.53 |
  | S2M2-M, full resolution (≈ 2 s per set) | 4.40 | 1.86 | 2.65 | 3.99 |

> **Licence.** The code is Apache-2.0. The network weights in `models/` derive from S2M2 and are **CC BY-NC 4.0 (non-commercial)**:
> see [MODEL_LICENSE.md](MODEL_LICENSE.md).

## Contents

- [Default configuration](#default-configuration)
- [Modes](#modes)
- [Networks](#networks)
- [Safe cloud](#safe-cloud)
- [Finer columns](#finer-columns)
- [Checking an obstacle recording](#checking-an-obstacle-recording)
- [Requirements](#requirements)
- [Installation on a drone](#installation-on-a-drone)
- [Calibration and body masks](#calibration-and-body-masks)
- [Running](#running)
- [Topics and service](#topics-and-service)
- [Parameters](#parameters)
- [Performance](#performance)
- [Tools](#tools)
- [How it works](#how-it-works)
- [What was verified](#what-was-verified)
- [Changes from the previous package](#changes-from-the-previous-package)
- [Troubleshooting](#troubleshooting)

## Default configuration

Since 2026-12-21 the launch files start the node with network `f8`, twice the column rate and the safe cloud, in depth mode
`refine`:

| | Default | To change it |
|---|---|---|
| Weights | `f8`: trained with real images as well | `network:=f7` ([Networks](#networks)) |
| Column rate | twice the standard rate on all four pairs (with network `f8` in the modes `f7` and `refine`) | `columns:=1` ([Finer columns](#finer-columns)) |
| Cloud | safe cloud: a pixel measured without trust still gives a point | `safe_cloud:=false` ([Safe cloud](#safe-cloud)) |
| Depth mode | `refine` | `depth_mode:=f7` or `refine4` ([Modes](#modes)) |

**Rate.** Twice the column rate costs GPU time. On an Orin NX at 612 MHz the default publishes 15.0 clouds per second from 25 Hz
cameras (66.8 ms of GPU per set, about 100 ms from the images to the cloud). `columns:=1` keeps the rest and publishes 25.0 per
second (38.4 ms per set, 53 ms). At a GPU clock of 918 MHz the default is estimated at about 22 per second (not measured).

**The behaviour before 2026-12-21** (network `f7`, standard column rate, only trusted pixels in the cloud; outputs byte-identical
to the earlier package):

```bash
ros2 launch depth_estimation_ros2 depth_estimation_omninxt.launch.py pointcloud_frame_id:=nxt3 network:=f7 columns:=1 safe_cloud:=false
```

**Why this default.** A map builder that clears every direction of the cloud without a point opens whatever the depth misses. In
a recorded flight in front of a tall box painted in bands (drone nxt10, 2026-12-17: 117 sets, climbing past the box and hovering
3.2 m and 2.3 m from it; none used in training) the earlier default measured the wall *through* the box's white parts, or left
them without points, and the map opened the box. The three changes close it for different reasons: `f8` no longer trusts most of
what it gets wrong, the safe cloud gives those pixels a point, and twice the column rate measures what is too narrow for the
standard cells.

| All 117 sets, mode `refine`, desktop engines | `f7` | `f8` | `f8` + safe cloud | `f8` at columns 2 | `f8` at columns 2 + safe cloud (default) |
|---|---|---|---|---|---|
| Map builder's check ([`scripts/obstacle_check.sh`](#checking-an-obstacle-recording)) | fail | fail | pass | pass | pass |
| Voxels behind the box that the map frees (of 132) | 51 | 6 | 0 | 0 | 0 |
| Rays the map builder casts through the box that nothing stops (of 6010) | 57 | 45 | 0 | 27 | 0 |
| Stricter test of the recording (rays every 2 cm, 10 cm voxels): sets that let a ray through | 53 | 18 | 2 | 2 | 0 |
| ... rays that get through, of 246 402 | 7574 | 3131 | 111 | 313 | 0 |
| The box's white top while climbing past it: measured right with trust / placed behind the box with trust | 14 % / 51 % | 24 % / 9.4 % | as `f8` | 98 % / 0.7 % | as columns 2 |
| The box's white band from 2.3 m: measured right with trust | 68 % | 98 % | as `f8` | 100 % | as columns 2 |
| Clouds per second, Orin NX at 612 MHz, 25 Hz cameras | 25 | 25 | 25 | 15 | 15 |

The safe cloud cannot move a value the network trusts: what `f8` with the safe cloud still lets through is the box top measured
behind the box *with* trust. Twice the column rate measures the top, and the safe cloud covers what it stays unsure about.

## Modes

One launch argument, `depth_mode`, selects what runs after the cameras (default `refine`):

```bash
ros2 launch depth_estimation_ros2 depth_estimation_omninxt.launch.py pointcloud_frame_id:=nxt3 depth_mode:=refine4
```

| `depth_mode` | Pipeline | Engine in `models/` | GPU per set, Orin NX at 612 MHz: columns 2 (default) / columns 1 | Off by > 10 %, 0.3-7 m / 8-12 m (`f7`, columns 1) |
|---|---|---|---|---|
| `f7` | the network alone | `<network>_b224_s2d_c20.plan` (columns 2), `<network>_b224_s2d.plan` (columns 1) | 64.8 / 36.4 ms | 6.82 / 16.21 % |
| `refine` (default) | the network + the fine refinement stage `refine_model` (default `f7_refine_r26_fast.frf`) | the same | 66.8 / 38.4 ms | 5.13 / 10.23 % |
| `refine4` | the network + refinement 4 (below), at the standard column rate | `<network>_b224_s2d_t6s.plan` | – / 43.1 ms | 4.72 / 9.14 % |

GPU times: `depth_offline` on the Orin NX (median per set, the whole GPU path in one CUDA graph; columns 1 on 2026-12-18, where
918 MHz gave 25.2 / 26.5 / 29.8 ms; columns 2 on 2026-12-21). Accuracy: the share of pixels whose range is off by more than 10 % on
the TartanAir development sets (`tdev` + `tdevT`), from the deployed pipeline on the Orin NX (each mode with its own engine). The
node at 25 Hz cameras and 612 MHz: the default (`refine`, columns 2) 15.0 clouds per second, about 100 ms from the images to the cloud; with
`columns:=1`, `refine` 25.0 per second, none skipped, 53 ms; `refine4` 23.9 per second (about 1 set in 25 skipped) and, at 918 MHz, 25.0
per second (none skipped, 38 ms). **`refine4` does not keep 25 Hz at the fleet's 612 MHz GPU cap.** `depth_mode:=refine4` runs at
the standard column rate: the column default follows the mode.

The mode is not set in the parameter files: an entry under the node's name there would win over the launch argument (as for
`pointcloud_frame_id`). For one drone it may go into `config/calibration/drone_params.yaml`.

### Refinement 4

Round 33's method ("F7 + refinement 4" on the results page), ported to the package's CUDA kernels. In order, after the network:

1. **Side choice at F7's upsampling head** (`src/side_choice.cu`, `models/f7_side_r33.fsc`). Where the head mixes cells of different
   depth, the deployed head takes the heaviest cell. Refinement 4 takes the side (foreground or background) with the larger head
   weight instead. Then, at the pixels where the head's cells span a depth ratio of 1.3 or more, a small network
   (55 inputs, 32-32 hidden units, 12 kB) chooses between the background side, the foreground side and the soft mix. Its inputs are
   the head's weights, colours, a stereo matching cost of both sides and similarities of the refinement stage's image features.
   A change must win by a margin of 0.4. The protection detector of step 2 marks thin structures (probability above 0.5). A change
   towards nearer is undone within 8 pixels of a marked pixel unless it wins by 0.85; a change towards farther is undone at a marked
   pixel.
2. **The refinement stage** `f7_refine_r28_xsm65_p1.frf` with its **protection mask** (`f7_protect_r30.fpd`, threshold 0.15, see
   below), computed on step 1's head output.
3. **A second smoothing pass** on the stage's output, without a network (the stage's value smoothing, tau 0.15, with its rule).
4. **A band-stop of the correction** (`src/band_stop.cu`). Where the surroundings are smooth (no depth edge, depth range within
   10 %), using the largest smooth window of 28, 14 or 10 pixels, the stage's correction becomes its mean over the window plus its
   pixel-scale part. The band in between is removed.
5. **A same-surface window lookup** in the merge (`src/sph_fused.cu`, `sph_fuse_seg`). Each window ray takes the bilinear mix of
   the 2 × 2 grid pixels around it that lie on the nearest pixel's surface (inverse range within a factor 1.1). It keeps the nearest
   pixel's value when fewer than two pixels qualify, or when that pixel is a local peak of the inverse range (no neighbour nearer).

Refinement 4's files and settings are fixed: `refine_model`, `refine_model2`, `protect_model`, `protect_threshold` and
`disp_offset` are not used in this mode. The side choice checks that the stage file's encoder is the one it was trained with.

Accuracy on the Orin NX (development sets, pixels off by more than 10 %; every guard of the round-23 rule):
- **Against `refine`:** 0.3-7 m 4.72 % vs 5.13 %, 8-12 m 9.14 % vs 10.23 %. Thin-structure detection +0.28 / +0.45 points on
  `tdev` / `tdevT`, wire and line detection on `tdevT` +0.36 / +0.50. The overall share of wrong pixels is 0.18-0.21 points lower on
  the three TartanAir sets. No guard is worse.
- **Against round 30's stage with the protection mask** (37.8 ms): 4.72 / 9.14 vs 4.88 / 9.54. Wire detection on `tdevT` is 0.09
  points lower; every other guard is better or equal.

Where the time goes (612 MHz): the side choice about 4.5 ms of GPU per set. That is the stereo costs ~1.0, the image features ~0.7-1.0,
the protection detector ~0.9 (on its own CUDA stream), the network 0.5 and the rest 1 ms. The second pass and the band-stop add
~1.0 ms and the window lookup 0.4 ms. The engine is the round-27 `t6s` engine (the CNN backbone and the transformer may use INT8 too:
1.3 ms faster than `f7_b224_s2d.plan`).

Verification of the port:
- Every step was compared with the research code (PyTorch), on the same inputs. The head output matches within 6e-6 px and the
  second pass within 1.1e-5 px. The side choice made the same decisions at every one of 35,770 pixels of two check sets. The
  band-stop matches within 1e-6. The window lookup matches the research code as closely as the deployed lookup does.
- The `f7` and `refine` modes give the same outputs as the previous version bit for bit (desktop, the synthetic check sets).

## Networks

Two sets of weights of the same architecture ship in `models/`; the launch argument (and ROS parameter) `network` picks one. The
three depth modes work with either: the refinement stages are used as they are.

```bash
ros2 launch depth_estimation_ros2 depth_estimation_omninxt.launch.py pointcloud_frame_id:=nxt3 network:=f7
```

| `network` | Weights | Files |
|---|---|---|
| `f7` | round 19: trained on synthetic scenes only; the default until 2026-12-21. It has no weights for finer columns and runs at the standard column rate | `f7_b224_s2d.*` |
| `f8` (default) | round 35: the same architecture, trained in addition on real fisheye stereo (fleet flights of May and June 2026 and public pairs, labelled by a larger stereo network), on pasted 3-D obstacles and with sensor noise; the box flight below and every December flight were kept out of its training | `f8_b224_s2d.*`; at twice the column rate `f8_b224_s2d_c20.*`, weights trained for that view ([Finer columns](#finer-columns)) |

Why `f8` exists: with `f7`, low-texture obstacles whose tone is close to what is behind them (a white box in a white hall) were
partly measured as the wall behind them, with full trust, so a map built from the cloud cleared space inside the obstacle
("see-through"). `f7` had never seen a real image, and bright uniform regions in its synthetic training scenes are sky or far walls.

| | `f7` | `f8` |
|---|---|---|
| Held-out flight around a banded box (nxt10, 2026-12-17), trusted points behind the box: climb / hover | 7.9 % / 0.7 % | 1.6 % / 0.0 % |
| ... share of the box seen (right and trusted): climb / hover | 77 % / 93 % | 89 % / 100 % |
| Held-out fleet flights, trusted see-through of all labelled pixels / of the core of foreground structures | 0.23 % / 2.86 % | 0.06 % / 0.29 % |
| Places never seen (public fisheye stereo), range error above 1 px of disparity | 5.9 / 2.2 / 3.1 % | 3.6 / 1.5 / 2.3 % |
| Places never seen with LiDAR-measured range (public M3ED, 12 sequences: drone among obstacles, forest, outdoor), error above 1 px / trusted see-through | 3.94 % / 1.54 % | 3.63 % / 1.25 % |
| Pasted obstacles on the Orin engine (public images): trusted see-through / seen | 3.49 % / 57 % | 0.75 % / 73 % |
| Synthetic development sets (`tdev` + `tdevT`), off by > 10 %, 0.3-7 m / 8-12 m, mode `f7` on the Orin | 6.82 / 16.21 % | 6.87 / 16.65 % |
| GPU per set on an Orin NX at 612 MHz: `f7` / `refine` / `refine4` | 36.4 / 38.4 / 43.0 ms | 36.3 / 38.3 / 43.0 ms |

Measured 2026-12-20 (`work/design_r35` of the development tree; box and fleet numbers in mode `refine` with the desktop FP16 engine,
obstacle numbers through the Orin INT8 engines, LiDAR numbers with the PyTorch network; the M3ED data were used for testing only). The speed is the same: same layers, same engine recipe; the INT8
ranges of `f8` come from the same 200 calibration sets as those of `f7`.

What it costs: on the synthetic development sets, with which every earlier version was accepted, `f8` is slightly worse (off by
more than 10 %, 0.3-7 m / 8-12 m: mode `f7` 6.87 / 16.65 % instead of 6.82 / 16.21 %, `refine` 5.16 / 10.39 % instead of 5.13 / 10.23 %,
`refine4` 4.82 / 9.36 % instead of 4.72 / 9.14 %; the refinement stages were trained on the outputs of `f7`), and it detects 0.9-1.4 %
fewer of the synthetic thin, wire and line pixels. Wires pasted with exact geometry into real flight images are detected as often as with `f7` (96.5 vs
96.2 %) and trusted twice as often. It trusts about 1 point more of the pixels.

What `f8` does not solve: a flat obstacle narrower than about 5 degrees (20 cm at 2 m) whose brightness is within about 10 % of
what is behind it is still measured as the background about 5 % of the time with trust (8 % with `f7`).

`network` is taken from the launch argument, like `depth_mode`: an entry under the node's name in a parameter file would win over
it. With `engine_path` set, that engine is used and `network` is ignored. Engines: `scripts/download_models.py` installs the
prebuilt Orin engines of both networks (`--networks f8` for the default network only); `scripts/build_engine.py --network f7
[--scope t6s]` builds one.
The comparisons of this section were made at the standard column rate.

## Safe cloud

On by default; `safe_cloud:=false` turns it off. Every pixel the network measured **without trust** still gives a
point: on the nearest of the surfaces seen around it, each continued along its own slope. Trusted pixels are untouched, the whole
field of view is covered, and it costs no GPU time.

```bash
ros2 launch depth_estimation_ros2 depth_estimation_omninxt.launch.py pointcloud_frame_id:=nxt3 safe_cloud:=false   # trusted pixels only
```

**Why.** The planner's map builder clears every direction that holds no point. A pixel the network marks as unsure is dropped from
the cloud, so the map reads "I do not know" as "free". This is how the banded box of 2026-12-17 left the map: on the box's white
top `f8` gets 54 % of the pixels wrong and marks 94 % of those as unsure, and the map cleared straight through them. With the
safe cloud an unsure pixel is taken to belong to the nearest surface next to it, so the direction stays closed.

**It relies on the network knowing where it is unsure.** `f8` does. `f7` is wrong *with* trust on that box top (it marks 38 % of
its wrong pixels), and no rule can protect a pixel that carries a confident wrong value: use `f8`.

**Effect** on the first 57 sets of that recording (mode `refine`, standard column rate, counted the way the map builder works; see
[Checking an obstacle recording](#checking-an-obstacle-recording)):

| | rays through the box that nothing stops (of 2032) | voxels behind the box that the map frees (of 132) |
|---|---|---|
| `f8` | 36 | 6 |
| `f8` + safe cloud | **0** | **0** |
| `f7` | 43 | 35 |
| `f7` + safe cloud | 12 | 4 |

**What it costs.** Safe points sit where an obstacle *may* be. Measured with `f8`:

| | cloud as before | safe cloud |
|---|---|---|
| Independent LiDAR truth (M3ED, 12 sequences): points nearer than the truth by more than 15 % | 0.83 % of the pixels | 1.86 % |
| ... foreground structures with a point on them / inner parts of objects | 70 % / 86 % | 85 % / 94 % |
| ... pixels off by more than 1 px | 3.57 % | 3.58 % |
| Map of the box room after the 57 clouds: occupied voxels / free voxels | 4175 / 44787 | 4556 / 42567 (most new ones touch a voxel that was occupied) |
| Node on the Orin NX at 612 MHz, 25 Hz cameras, standard column rate: clouds per second / images → cloud / GPU per set | 25.0 / 47 ms / 38.0 ms | 25.0 / 50 ms / 38.0 ms |

**What stays uncertain close to the drone.** Counted on 42 held-out fleet sets over every pixel nearer than 4 m: 5.5 % of
them are seen by one camera of the pair only (11 % with obstacles pasted in), and no pair can measure those; of the pixels both
cameras see, `f8` leaves 5.1 % without trust (13.4 % with pasted obstacles); in the recorded scenes half of those lie within
3 px of a jump in depth. This doubt is information: at `trust_min` 0.6 instead of 0.7 the pixels without trust drop to 3.9 % (9.4 %) and the pixels that are
wrong with trust rise from 0.15 to 0.24 % (0.53 to 0.77 %), about one wrong pixel for fifteen gained; a further training run that
weights the near field lands on the same trade. In the map (0.2 m voxels) 0.96 % of the obstacle voxels inside 4 m get no point
from `f8` (3.9 % on pasted obstacles), 0.57 % (1.1 %) with the safe cloud; the ones that stay empty are narrow obstacles (2-3
network cells: 25 %) and obstacles in the tone of their background (11 %).

**Settings.** `safe_fill_radius` (8 window pixels = 3.6°): how far a trusted surface may be from an unsure pixel. Larger closes wider
unsure regions and thickens objects more (LiDAR truth, points too near: radius 5 1.53 %, 8 1.86 %, 12 2.08 %; the box passes from
6). Keep `trust_min` at 0.7 with it: a stricter trust hands pixels that were right to their neighbours (trust 0.9: pixels off by
more than 1 px 3.58 → 4.43 %).

**Limits.**

- An unsure pixel with no trusted surface within the radius still gives no point.
- A wrong value that the network trusts is not touched; only resolution helps there ([Finer columns](#finer-columns)).
- Gaps narrower than the radius between two objects close when the gap itself is unsure.
- Safe points say "possibly occupied": good for keeping a map closed, not for measuring a surface.

## Finer columns

The default with network `f8` in the depth modes `f7` and `refine` (launch argument `columns`, default `auto`): the network runs
at twice the column rate, the direction of the baseline, on **all four pairs**. `columns:=1` runs it at the standard rate. Rows,
outputs, topics and the safe cloud are the same at both settings, and nothing is windowed: the whole field of view is measured.

```bash
ros2 launch depth_estimation_ros2 depth_estimation_omninxt.launch.py pointcloud_frame_id:=nxt3 columns:=1   # standard rate: 25 clouds per second instead of 15 at 612 MHz
```

**Why.** The network matches on cells of 8 fine pixels, 1.8° wide. A flat obstacle in the tone of its background is found from
its edges and needs about three cells: 5.4°, which a 30 cm box fills only up to 3.2 m. Narrower than that the network measures the
background behind it or gives no trusted value; the safe cloud then keeps the map closed, but the obstacle is not *measured*. This
is the banded box of 2026-12-17: its white top was 2.9 cells wide at 3.3 m. Resolution along the baseline is what counts: with the
same weights on the same view, 44 % of that top is right at the standard rate, 77 % at 1.5 times and 99 % at twice the column rate;
twice the row rate instead gives 79 %.

| | `columns` 1 | 1.5 (tested; its weights are not shipped) | 2 (default) |
|---|---|---|---|
| Network cell along the baseline | 1.82° | 1.21° | 0.91° |
| Window of each pair | 131° | 116° | 116° |
| Box recording, first 57 sets, mode `refine`: rays unstopped of 2032 / voxels freed of 132 | 36 / 6 | 22 / 1 | 8 / 0 |
| ... with the safe cloud | 0 / 0 | 0 / 0 | 0 / 0 |
| The box's white top, the network alone on a flat view of the pair: right with trust / behind with trust | 35 % / 4.0 % | 72 % / 9.3 % | 88 % / 0.1 % |
| Pasted flat columns narrower than 2 cells (run level): with a right, trusted point / seen through with trust | 55 % / 9.1 % | | 73 % / 3.0 % |
| Synthetic sets with truth, pixels inside 4 m: right with trust (desktop engine / Orin engine) | 90.6 % / 90.5 % | 90.3 % / 90.1 % | 89.8 % / 89.6 % |
| Orin NX at 612 MHz: network / GPU per set | 35.6 / 38.0 ms | 46.6 / 50.6 ms | 62.0 / 66.3 ms |
| Node with 25 Hz cameras and the safe cloud: clouds per second / images to cloud | 25.1 / 53 ms | 19.8 / 85 ms | 15.0 / 100 ms |

Twice the column rate is the setting that measures that box top; 1.5 times is not enough for it (a tenth of the top is still
measured behind, with trust), which is why only the weights for 2 ship. Through the whole pipeline, on all 117 sets of the
recording, the numbers are in [Default configuration](#default-configuration). The price is the rate. With the GPU clock of the round-34 test (918 MHz, GPU time × 0.69) the
estimates are 25, 25 and about 22 clouds per second.

**What it does not add.** The cameras (1280 × 800 fisheyes, 252 pixels per radian) resolve 4.4 pixels per degree at the centre of
the lens and 4.7-4.9 between 30° and 60° from it, along a line through the centre. That is what the standard setting samples along
the baseline, and the finer settings are resampled from the same 4.4 px/deg camera pieces: they add **no detail from the
camera**. What changes is the angle that the network's cells, fixed at 8 input pixels, cover; the gain comes from there.

**Why columns and not rows.** Stereo measures the shift between the two cameras along the line that joins them, so resolution
along that line is what separates a narrow obstacle from its background. On the box top, twice the rows alone gives 79 % right,
twice the columns alone 99 %, twice both 98 %: no better than the columns alone for twice their pixels. The rows stay at
3.9 px/deg (the cameras have 4.4 to 6.4 across a line through the centre, so a little detail is left there).

**The weights.** `models/f8_b224_s2d_c20.onnx` is not the standard `f8` file at another size: it carries weights trained for this
view (8000 further steps with every training run seen at twice the column rate). The standard weights work at finer columns too,
but lose trust on surfaces nearer than 2 m; and one set of weights trained for both views trusts more wrong pixels at the
standard rate. `f7` has no file for finer columns: `network:=f7` runs at the standard rate. The code also accepts `columns:=1.5`
(engine `<network>_b224_s2d_c15.plan`); weights for it are not in the repository.

**The windows.** A pair measures nothing within one disparity of the left edge of its window; the neighbouring pair covers that
band. The finer settings keep 116° windows (90° plus the disparity of 0.3 m, `range_min`), the narrowest that leave no blind band
down to that range. `columns_grid_w` sets the window in grid columns (a multiple of 32, at most 512; default 512 at 2): narrower is faster and blind to near objects where two pairs meet (448 columns at `columns: 2`: 102° windows, 58.6 ms per
set, blind bands for objects nearer than 0.7 m).

**How it runs.** Engine and head work on the fine-column grid; a pooling step brings disparity, visibility and confidence back to
the standard grid (per pixel the nearest trusted fine column), and the refinement stage, the warp and the fusion run as shipped on
a second, standard rectification. So the outputs have the size and the meaning they always had.

**Limits.**

- Not with `depth_mode:=refine4`: that mode runs at the standard column rate.
- At twice the column rate the benchmarks disagree about near surfaces: on pasted obstacles at 1-2 m 71 % of the pixels are right
  and trusted (85 % at the standard rate), and trusted see-through on LiDAR truth is 1.6 % of the pixels (1.2 %); on the real box
  and on the synthetic sets the near field is as good as at the standard rate (table).
- An engine for a new input width takes about half an hour to build on the Orin (the first attempt fails in TensorRT's timing
  step; `scripts/build_engine.py` retries with the timings it left). `scripts/download_models.py` installs the shipped Orin
  engine instead when it loads.

## Checking an obstacle recording

`scripts/obstacle_check.sh <recording> <cloud dir>` counts, the way the planner's map builder works (0.2 m voxels; a voxel with one
point stops a ray; rays go to every border voxel of the local map), how a depth configuration keeps a recorded obstacle: the rays
through it that nothing stops, and the voxels behind it that the map ends up holding as free. It prints PASS when the map frees
nothing behind the obstacle and at most 1 % of the rays through it go unstopped. A recording holds the images of the four cameras,
the drone's pose per set and the obstacle as a box in the room frame (the format is in the script's header). The clouds come from
`depth_offline` with the settings to be checked; here the default configuration:

```bash
# sets.txt: one line per set = the four images and an output prefix "<cloud dir>/<stamp>"
ros2 run depth_estimation_ros2 depth_offline --engine models/f8_b224_s2d_c20.plan --mode refine --models models --columns 2 \
    --safe-fill 8 --calib <recording>/calibration/kalibr_imucam_chain.yaml --mask-dir config/body_masks/fleet --trust-min 0.7 \
    --list sets.txt
scripts/obstacle_check.sh <recording> <cloud dir>
```

For the standard column rate: `--engine models/f8_b224_s2d.plan --columns 1`. Without `--safe-fill` the cloud holds trusted pixels
only. The results on the box recording are in [Default configuration](#default-configuration).

## Requirements

- Jetson Orin NX 16 GB with JetPack 6.2.1 (CUDA 12.6, TensorRT 10.3, the `tensorrt` Python module), ROS 2 Humble.
- `libopencv-dev` (4.5 or newer), `libyaml-cpp-dev`. `cv_bridge`, PCL and ONNX Runtime are **not** needed any more.
- [`oak_ffc_4p_driver_ros2`](https://github.com/lis-epfl/oak_ffc_4p_driver_ros2) publishing the four cameras separately
  (`publish_cams_individually: true`), compressed or raw, with one common stamp per set.
- The calibration of the drone as a kalibr / OpenVINS camera chain (the file the VIO uses).

Other NVIDIA GPUs work too (the package is developed and tested on a desktop RTX GPU): build the engine with
`scripts/build_engine.py --precision fp16` and pass `-DTENSORRT_INCLUDE_DIR=... -DTENSORRT_LIBRARY=...` to CMake if TensorRT is not
in a system path.

## Installation on a drone

`swarm-nxt`'s `drones_update.yml` does steps 1, 2 and 4. Step 3 is done once per drone.

```bash
# 1. clone
cd ~/ros2_swarmnxt_ws/src
git clone https://github.com/lis-epfl/depth_estimation_ros2

# 2. engines for this board: f8_b224_s2d_c20.plan (the default configuration), f8_b224_s2d.plan (columns:=1), f8_b224_s2d_t6s.plan
#    (refine4) and the two of network f7. On an Orin with JetPack 6 (TensorRT 10.3) the ones shipped in models/ are installed after
#    a load check; elsewhere they are built (several minutes each, once; --networks f8 --engines default builds only the first
#    two). Nothing is downloaded.
cd depth_estimation_ros2
python3 scripts/download_models.py

# 3. calibration of THIS drone (and, optionally, its own body masks; see below)
cp /path/to/kalibr_imucam_chain.yaml config/calibration/kalibr_imucam_chain.yaml

# 4. build
cd ~/ros2_swarmnxt_ws
colcon build --symlink-install --packages-select depth_estimation_ros2
source install/setup.bash
```

The engines (the `models/*.plan` files without `orin_trt` in their name) belong to the board they were built on (GPU model and
TensorRT version). After a JetPack upgrade, delete them and run `python3 scripts/download_models.py` again. Building a mixed-precision engine from scratch can crash on
TensorRT 10.3 (a TensorRT bug while timing one INT8 layout; with the shipped engines no build is needed there); the script then builds an
FP16 engine instead (16 minutes at the standard column rate; about a fifth slower to run). Engine, calibration and `drone_params.yaml` are not tracked by git, so
updating the package keeps them.

With `--symlink-install` the launch files find the engine and the calibration in the source folder, also when they were added
after the build. Without it, rebuild the package after adding them.

## Calibration and body masks

### Calibration (required)

`config/calibration/kalibr_imucam_chain.yaml`: `cam0` .. `cam3` in the order of the camera topics (CAM_A .. CAM_D), each with
`intrinsics`, equidistant `distortion_coeffs`, `resolution` and `T_imu_cam` (or `T_cam_imu`). See
[config/calibration/README.md](config/calibration/README.md). The node prints, at start-up, where each camera sits and looks; the
four cameras must come out about 90° apart, cam0 → cam1 → cam2 → cam3 around the ring.

The points are published in the frame the calibration refers to (the IMU / body frame: x forward, y left, z up). If the planner's
drone frame is a different one, give `body_from_calib` (4 × 4 transform).

Optional refinements from the fleet's self-calibration: the non-radial lens terms (`lens_terms_file`) and the image-circle radius
of each lens (`lens_theta_max`). Without them the node uses a 103° half field of view.

### Body masks (recommended)

Each camera sees the propeller guard as a translucent band in the lower part of its image. Unmasked, it produces close false points.
A mask is a PNG per camera in fisheye pixels (255 = keep, 0 = drone).

- `config/body_masks/fleet` (default): the pixels kept on **all** of nxt1, nxt3 and nxt6, shrunk by 6 px. Safe for every drone of
  this airframe; it hides about 2 % (measured on nxt3: 89.8 % of the window pixels get a value with the fleet mask, 91.8 % with its own) of the view that a drone's own mask keeps.
- `config/body_masks/nxt1`, `nxt3`, `nxt6`: masks made for those drones.
- For another drone, record a flight and run

  ```bash
  python3 scripts/make_body_masks.py --bag ~/bags/flight1 --calib config/calibration/kalibr_imucam_chain.yaml \
      --out config/body_masks/nxt7
  ```

  then look at `config/body_masks/nxt7/overlay.jpg` and set `body_mask_dir` in `config/calibration/drone_params.yaml`.

### Per-drone settings

`config/calibration/drone_params.yaml` (not tracked by git) is loaded after the package's parameter file when it exists:

```yaml
depth_estimation_node:
  ros__parameters:
    lens_terms_file: "/home/lis/ros2_swarmnxt_ws/src/depth_estimation_ros2/config/calibration/lens_terms.env"
    lens_theta_max: [1.808444, 1.808444, 1.808444, 1.818816]
    body_mask_dir: "/home/lis/ros2_swarmnxt_ws/src/depth_estimation_ros2/config/body_masks/nxt3"
```

## Running

```bash
# cameras
ros2 launch oak_ffc_4p_driver_ros2 oak_ffc_4p_driver_omninxt.launch.py
# depth (on a drone; swarm-nxt's launch file includes this one and sets the frame to the drone's name)
ros2 launch depth_estimation_ros2 depth_estimation_omninxt.launch.py pointcloud_frame_id:=nxt3
# development settings (debug picture and timing report on)
ros2 launch depth_estimation_ros2 depth_estimation.launch.py
```

Launch arguments: `depth_mode` (`f7`, `refine` (default) or `refine4`, see [Modes](#modes)), `network` (`f8` (default) or `f7`),
`columns` (`auto` (default), `1` or `2`), `safe_cloud` (`true` (default) or `false`), `params_file` (default
`config/depth_omninxt_params.yaml`), `drone_params_file` (default `config/calibration/drone_params.yaml` if it exists),
`pointcloud_frame_id`.

In Foxglove or RViz: add `/depth/pointcloud/combined` (frame = `pointcloud_frame_id`) and, with `debug_grid: true`,
the image `/depth/debug_grid/compressed`.

## Topics and service

| | Name | Type | |
|---|---|---|---|
| Sub | `/oak_ffc_4p_driver_node/CAM_A..D/compressed` | `sensor_msgs/CompressedImage` | the four cameras (`input_image_topics`); raw `sensor_msgs/Image` with `use_compressed_image: false` |
| Pub | `/depth/pointcloud/combined` | `sensor_msgs/PointCloud2` | all points, `x y z` float32, unorganised, stamped with the image stamp |
| Pub | `/depth/pointcloud/cam_0..3` | `sensor_msgs/PointCloud2` | per camera, with `publish_camera_pointclouds: true` |
| Pub | `/depth/debug_grid/compressed` | `sensor_msgs/CompressedImage` | with `debug_grid: true`: the four depth windows, top = all measured pixels, bottom = the pixels in the cloud |
| Pub | `/depth/pointcloud/safe_points` | `sensor_msgs/PointCloud2` | with `safe_cloud: true` (the default): only the points the safe cloud added (they are also in the combined cloud); for a look, built when subscribed |
| Srv | `/depth_estimation_node/get_camera_info` | `depth_estimation_ros2/srv/GetCameraInfo` | pose and field of view of each camera window in the point-cloud frame |

`get_camera_info` reports, per camera, the optical centre, an orientation with z along the window centre (camera azimuth, 8° up),
x to the right and y down, and the cone in which the node measures depth (110° × 100° by default: inside 120° × 100° more than
99.6 % of the directions have a value; the corners of the 120° × 120° window do not).

## Parameters

| Parameter | Default | |
|---|---|---|
| `input_image_topics` | CAM_A..D `/compressed` | four topics, in the camera order of the calibration |
| `use_compressed_image` | `true` | `false`: raw images (`bgr8`, `rgb8`, `mono8`) |
| `sync_policy`, `sync_slop_seconds` | `exact`, `0.005` | `exact`: identical stamps; `approx`: within the slop |
| `calibration_file` | `config/calibration/kalibr_imucam_chain.yaml` | camera chain of the drone |
| `lens_terms_file` | `""` | optional non-radial lens terms |
| `lens_theta_max` | `[0, 0, 0, 0]` | optional image-circle radius per camera, in focal lengths |
| `lens_fov_limit_deg` | `103` | half field of view when `lens_theta_max` is 0 |
| `body_from_calib` | identity | 4 × 4 row-major transform from the calibration frame to the published frame |
| `body_mask_dir` | `config/body_masks/fleet` | folder with `cam0.png` .. `cam3.png`; `""` = none |
| `depth_mode` | `refine` (set by the launch argument) | `f7`, `refine` or `refine4`, see [Modes](#modes) |
| `models_dir` | `models/` (set by the launch files) | folder of the model files and engines; relative model names and the default engine are looked up there |
| `network` | `f8` | which weights: `f8` (round 35, trained with real images) or `f7` (round 19, synthetic training only); see [Networks](#networks). Set by the launch argument |
| `engine_path` | the engine of the network, the mode and the column rate in `models_dir` | TensorRT engine built on this machine: `<network>_b224_s2d_c20.plan` (columns 2), `<network>_b224_s2d.plan` (columns 1) or `<network>_b224_s2d_t6s.plan` (`refine4`). With it set, `network` is ignored and the column rate is 1 unless `columns` says otherwise |
| `refine_model` | `f7_refine_r26_fast.frf` in the shipped configs (and in mode `refine` when not set) | fine refinement stage of mode `refine` (see below): weights file, absolute or in `models/` (also `f7_refine_r25.frf` = round 25, the default until 2026-12-08, the best thin-structure detection; `f7_refine_r26_min.frf` = round 26, the cheapest; `f7_refine_r25_fast.frf` = round 25; `f7_refine_r24c2w.frf`, `f7_refine_r24.frf`, `f7_refine_r24_fast.frf`, `f7_refine_r24c2.frf` = round 24; `f7_refine.frf` = round 23); `""` = off |
| `refine_model2` | `""` | mode `refine`: optional second refinement pass (round 28): the stage run again on the first pass's output with its own weights file (same formats as `refine_model`, absolute or in `models/`; none is shipped); needs `refine_model`, ignored without it |
| `protect_model` | `""` | mode `refine`: learned protection mask for the refinement stage's rule (round 30, `f7_protect_r30.fpd`; see "Protection mask" below; part of `refine4`), absolute or in `models/`; needs a `refine_model` with the rule it was trained for (the r28 `*_p65` files; the node stops at startup with any other); acts on the first pass only |
| `protect_threshold` | `0.0` | threshold on the mask's probability; 0 = the file's own (0.10) |
| `disp_offset` | `0` | engine disparity offset correction in grid px (see below; off by default; keep it off with the round-25 and round-26 weights `f7_refine_r25*.frf`, `f7_refine_r26*.frf`, the shipped default included) |
| `pointcloud_frame_id` | `drone_centroid` | frame of the clouds |
| `publish_combined_pointcloud`, `combined_pointcloud_topic` | `true`, `/depth/pointcloud/combined` | |
| `publish_camera_pointclouds` | `false` | per-camera clouds (built only when subscribed) |
| `trust_min` | `0.9` (`0.7` in `depth_omninxt_params.yaml`) | keep a point when its trust (confidence × visibility, 0..1) is at least this |
| `range_min`, `range_max` | `0.3`, `40.0` | metres from the camera |
| `point_stride` | `1` | every n-th window pixel in both directions |
| `keep_filled_pixels` | `false` | also publish pixels filled from a neighbour (no trust value) |
| `camera_info_hfov_deg`, `camera_info_vfov_deg`, `camera_info_tilt_deg` | `110`, `100`, `8` | what `get_camera_info` reports |
| `debug_grid`, `debug_grid_every` | `false`, `3` | debug picture, every n-th set |
| `verbose` | `false` | rate, timing and latency every 5 s |
| `safe_cloud` | `true` (set by the launch argument) | pixels measured without trust give a point on the nearest surface seen around them, so a map that clears directions without points stays closed there; `false`: only trusted pixels give points; see [Safe cloud](#safe-cloud) |
| `safe_fill_radius` | `8` | window pixels (2.2 per degree) within which a trusted surface is looked for |
| `columns` | `0` = the launch argument's `auto` | the network's column rate on all four pairs: `2` or `1`. `0`: 2 with network `f8` in the modes `f7` and `refine`, else 1; see [Finer columns](#finer-columns) |
| `columns_grid_w` | `0` | the pair windows at finer columns, in grid columns (0: 512 at 2 = 116°) |

**`trust_min` is the main setting to tune.** A dropped pixel has no point, and the planner treats directions without points inside
the reported field of view as free. On the synthetic check sets (see below) the cloud keeps 94 % of the measured pixels at
0.9 and 98 % at 0.5; of the kept points 2.0 % / 2.3 % are off by more than 10 %. The flight videos and the
Foxglove bags of this project use 0.9.

The swarm configuration (`depth_omninxt_params.yaml`) uses 0.7 since 2026-12-09. A three-drone flight was replayed through
the planner's map builder (10 points per voxel) at 0.5 to 0.9: against 0.9, the map at 0.7 shows 126 % of the structure the
0.9 map confirms (145 % beyond 4 m) with 22 persistent voxels per map that the 0.9 map never confirms; 0.5 shows 133 % with
76 of those, 0.8 shows 119 % with 5. Below 0.9 the other drones of a swarm appear in the cloud (4 points per view at 0.9,
44 at 0.7, 85 at 0.5), so the map builder has to cut them out around the positions the drones send each other.

## Performance

The default configuration (network `f8`, twice the column rate, safe cloud, mode `refine`), measured on 2026-12-21 on the Orin NX at
612 MHz with this version:

| | columns 2 (default) | columns 1 |
|---|---|---|
| GPU time per set, mode `refine` (`depth_offline`, median) | 66.8 ms | 38.4 ms |
| ... of it the network / the rectification of the pairs | 62.0 / 3.1 ms | 35.7 / 1.2 ms |
| GPU time per set, mode `f7` | 64.8 ms | 36.4 ms |
| Building the cloud with the safe cloud (CPU, `depth_offline`) | 5.2 ms | 5.2 ms |
| Node with 25 Hz cameras: clouds per second / images → cloud | 15.0 / 96-102 ms (two runs) | 25.0 / 53 ms |

Everything below was measured with network `f7` at the standard column rate (the two networks take the same time).

Measured on 2026-12-18 with that configuration (`depth_offline`, median GPU time per set), Orin NX at 612 MHz / 918 MHz: `f7` 36.35 /
25.15 ms, `refine` 38.36 / 26.50 ms, `refine4` 43.08 / 29.78 ms (engine `t6s`). Every mode is about 0.4 ms faster than in the table
below because of round 27's faster fisheye → pieces step (`src/fisheye_pieces.cu`, same output bit for bit). The node at 25 Hz
cameras: see [Modes](#modes). The GPU clock is the fleet's cap of 612 MHz unless said otherwise. 918 MHz is the highest GPU clock of
the board's current firmware; setting it needs root (the fleet's boot service caps the GPU at 612 MHz).

Jetson Orin NX 16 GB, JetPack 6.2.1, GPU clock capped at 612 MHz (the fleet setting), mixed-precision engine, four 1280 × 800 JPEG
streams at 30 Hz (measured with the package of 2026-12-08):

| | cameras at 30 Hz | cameras at 25 Hz |
|---|---|---|
| Point clouds published | **26.9 Hz** (the newest set is always taken; about 1 set in 10 is skipped) | **25.0 Hz** (none skipped) |
| From the arrival of the images to the published cloud | 63 ms (max 80) | 46 ms (max 47) |
| GPU time per set (one CUDA graph: preprocessing, rectification, network, merge) | 37.2 ms | 37.2 ms |
| ... with the fine refinement stage, round-23 weights `f7_refine.frf` (measured 2026-12-04) | 39.5 ms: **25.4 Hz** out | 39.5 ms: **25.0 Hz** out, none skipped, 48 ms image → cloud |
| ... with the round-26 weights `f7_refine_r26_fast.frf` (shipped configs; measured 2026-12-08) | 38.78 ms: **25.9 Hz** out | 38.78 ms: **25.0 Hz** out, none skipped, 47 ms image → cloud |
| ... with the round-25 weights `f7_refine_r25.frf` (the default until 2026-12-08; measured 2026-12-08) | 39.37 ms: **25.5 Hz** out | 39.37 ms: **25.0 Hz** out, none skipped, 48 ms image → cloud |
| ... with the round-26 weights `f7_refine_r26_min.frf` (measured 2026-12-08) | 38.47 ms: **26.1 Hz** out | 38.47 ms: **25.0 Hz** out, none skipped, 47 ms image → cloud |
| ... with `f7_refine_r25_fast.frf` (measured 2026-12-08, GPU time only) | 39.09 ms | 39.09 ms |
| ... with the round-24 weights `f7_refine_r24c2w.frf` (round-24 default; measured 2026-12-08, GPU time only) | 39.36 ms | 39.36 ms |
| ... with `f7_refine_r24.frf` (measured 2026-12-08, GPU time only) | 39.33 ms | 39.33 ms |
| ... with `f7_refine_r24_fast.frf` (measured 2026-12-08, GPU time only) | 39.07 ms | 39.07 ms |
| ... with `f7_refine_r24c2.frf` (measured 2026-12-08, GPU time only) | 39.20 ms | 39.20 ms |
| CPU: JPEG decoding, 4 threads in parallel | 5.9 ms per set | 5.9 ms per set |
| CPU load of the node | 0.55 core | |
| Memory of the node | 377 MB | |
| Points per cloud (trust ≥ 0.9) | about 208 000 | |

The refinement rows are `depth_offline` timings on the board (median GPU time per set, the whole GPU path in one CUDA graph; the
network alone reads 36.76 ms by this method on 2026-12-08, 36.8 ms on 2026-12-04), the rates and latencies come from the node with
the test publisher. The node's own report in those runs: 36.7 ms of GPU per set without the stage, 38.9 / 38.4 / 38.0 ms with
`f7_refine_r25.frf` / `f7_refine_r26_fast.frf` / `f7_refine_r26_min.frf`.

Engines: the shipped mixed-precision engine (INT8 + FP16) is the one in the table. An FP16 engine (`--precision fp16`, the fallback
when the shipped one does not fit the board) takes 45.5 ms of GPU per set on the same board, about 22 clouds per second, and is slightly
more accurate (synthetic check sets: 2.87 % of the pixels off by more than 10 %, against 3.10 % for the shipped engine and 2.81 % for
the PyTorch reference).

GPU stages, timed one by one: fisheye → pieces 2.7 ms, rectification 1.2 ms, network about 34 ms, head 0.2 ms, warp 0.2 ms,
merge 0.4 ms, download 0.2 ms. The images are not copied to the GPU: on the Jetson the GPU reads the decoding buffer directly.

The GPU is the limit: one set takes 37.2 ms, so with 30 Hz cameras the node delivers about 26.9 clouds per second and skips a
camera set when a newer one has arrived (the newest set is always processed; nothing queues up). Decoding runs on four CPU threads
and the cloud is built and published on its own thread, both in parallel with the GPU work.

### Fine refinement stage (on in the shipped configs)

At long range the disparity is small: at 10 m the rig sees about 1.9 px, so the network's typical matching error of 0.05-0.07 px is
already 3 % of the range, and many pixels end up off by more than 10 %. The stage (`src/fine_refine.cu`, since round 26 with `src/fine_refine_lat.cu` for the coarse-grid forms; shipped default
`models/f7_refine_r26_fast.frf`, 17 668 parameters on a coarser grid ("Round 26" below); `models/f7_refine_r25.frf`, the default until 2026-12-08,
9 700 parameters, the head of round 24's `models/f7_refine_r24c2w.frf`; the older `models/f7_refine_r24.frf` 8 100, round-23 `models/f7_refine.frf` 8 700) runs after the network's head and before
the warp, on each of the four runs:

1. a small encoder on the native 4.4 px/deg grey image pair, and 13 candidate disparities 0.25 px apart (±1.5 px) around the network's
   value, compared by cosine similarity of the features;
2. a convolutional head (two 3 × 3 layers, 16 then 32 wide, in `f7_refine_r25.frf`; 32 and 32 wide on 2 × 1 pixel blocks, with the similarities of every
   second row, in the shipped default `f7_refine_r26_fast.frf`; one 3 × 3 layer in the older files) that turns the 13
   similarities and the network's own disparity / confidence / visibility into a gated correction;
3. guards: (round-23 weights only) no change where the network's disparity varies by more than 30 % within 3 × 3 pixels (thin structures,
   depth edges); for both weights the correction averaged over the 5 × 5 neighbourhood of similar range (removes pixel noise on real images), and no change towards "farther"
   near strong disparity changes (5 × 9), so that wires are never pushed into the background (round-25 and round-26 weights: only at pixels near
   the window's nearest value, which a thin structure would occupy, so that the background next to an edge may still move farther).

Measured with the round-23 weights (`f7_refine.frf`; the round-24 files are described below the table) (pixels off by more than 10 % in
range, "8-12 m" = true range; drone-equivalent = the same pixels scaled to this rig's 0.15 m
baseline; all checks of the round-23 decision rule pass: thin / wire / line detection, false alarms next to wires, page metric):

| | network alone | with the stage |
|---|---|---|
| development sets, shipped engine on the Orin NX, 8-12 m | 16.2 % | **11.9 %** |
| ... drone-equivalent 8-12 m | 17.8 % | **12.9 %** |
| ... 12-20 m | 26.1 % | 18.6 % |
| ... median range error at 8-12 m | 3.2 % | 2.3 % |
| real flight (nxt3), walls at 6-8 m, against near-range references | 6.6 % | 5.1 % |
| real flight, walls at 8-12 m | 4.8 % | 4.3 % |
| real flight, floor at 8-12 m | 12.9 % | 11.0 % |
| real flight, frame-to-frame range noise at 6-12 m (67 ms / 200 ms apart) | 3.3 / 4.1 % | 3.2 / 4.0 % |
| Orin NX GPU time per set (612 MHz) | 36.8 ms | 39.5 ms |

The development sets are the project's TartanAir-based and synthetic evaluation frames (left out of training, but the stage's design
was chosen on them); the real-flight numbers come from a PyTorch replay of the same stage on one indoor flight (few pixels beyond 10 m). On real images the depth of walls is locally a little rougher
(3 × 3 range spread 0.7 → 1.5 %). The benchmark results of the stage are in the round-23 report.

**First round-24 weights (`models/f7_refine_r24.frf`).** Same stage and kernels, two changes found in round 24 (kept in every later file): a
16-channel encoder (round 23: 24 channels; about a quarter less work in the stage's feature kernel) and no 3 × 3 edge guard (with the
correction smoothing and its 5 × 9 no-farther rule the guard only discarded useful corrections; wire detection gets slightly better without
it). Development sets (PyTorch, same rule and checks as round 23), pixels off by more than 10 % at 8-12 m: 11.37 % with the round-23 weights
→ **11.18 %** (drone-equivalent 12.31 → 12.07 %), thin / wire / line detection slightly better, false alarms next to wires unchanged; the
CUDA kernels reproduce the PyTorch numbers. Real flight (nxt3): walls 8-12 m 4.1 % (round 23: 4.3 %), floor 8-12 m 11.1 % (11.0 %),
frame-to-frame noise at 6-12 m 3.1 / 4.0 % (3.2 / 4.0 %), wall 3 × 3 spread 1.4 % (1.5 %). GPU time: 0.191 ms instead of 0.220 ms per set on
the desktop (RTX 5070), and 39.33 ms instead of 39.52 ms per set on the Orin NX (measured on 2026-12-08: 0.19 ms less; the extrapolation from
the desktop had said 0.4). The kernels also accept 16-wide heads (`mid` 16): `models/f7_refine_r24_fast.frf` (16-channel
encoder, 16-wide head) matches the round-23 weights' accuracy (development sets 11.35 %, real flight equal or better) at 0.45 ms less
GPU time than round 23 (39.07 ms per set, measured on the Orin NX on 2026-12-08; desktop 0.151 ms against 0.220): `refine_model: "f7_refine_r24_fast.frf"` when
GPU time matters more than the last 0.2 points.

**Round-25 weights `models/f7_refine_r25.frf` (the shipped default until 2026-12-08):** the same stage, head and GPU work as `f7_refine_r24c2w.frf` (round 24's
default, below), fine-tuned from it for 12 000 steps (learning rate 6e-4) with two changes in training and one in the smoothing rule:

1. **The engine's disparity offset is simulated in training** (the network's disparity minus a random 0-0.03 px per sample). TensorRT
   builds read the disparity slightly low (the shipped Orin engine by 0.0165 px, an FP16 desktop engine by 0.011 px; see "Engine offset"
   below); the stage now removes that offset from the image evidence, at no extra cost and without the false alarms of a global
   `disp_offset` (keep `disp_offset` off with this file: the weights already correct it).
2. **Pixels that are far off stop pulling the fit:** the training loss is the absolute disparity error, capped at 30 % of the true
   disparity d for the first 6000 steps and then saturating smoothly (0.3 d · tanh(error / 0.3 d)), so the stage concentrates on the
   pixels it can fix instead of occlusions and mismatches; the smooth form lets the longer training improve the range without more
   false alarms next to wires.
3. **The "no change towards farther" rule protects only the pixels near the window's nearest value** (the pixels a wire or thin
   structure would occupy; `prot` 0.75 = a farther correction is dropped only where the network's disparity is above
   max − 0.75 × (max − min) of the 5 × 9 window): the background next to an edge may now move farther, which removes fattening around
   objects. The fraction is stored in the weights file (a version-3 file, written by `scripts/export_refine.py --prot 0.75`); builds of
   the package before round 25 refuse version-3 files with a clear error, and every earlier file gives bit-identical outputs with the
   new kernels.

Development sets with the network's disparity offset of the shipped Orin engine reproduced (0.0165 px), pixels off by more than 10 % at
8-12 m: **11.02 → 10.26 %** (−0.76 points [−0.92, −0.61]; drone-equivalent 11.84 → 11.08 %), 4-8 m 6.80 → 6.37 %, 12-20 m 16.38 → 15.13 %,
median range error 1.98 → 1.87 %, range bias +0.35 → −0.04 %; thin / wire / line detection better (+0.3 to +0.8 points), page metric
better; false alarms next to wires +0.07 / +0.01 / +0.10 points on the three sets (within the checks' tolerance: not reliably worse across
scenes). The first 6000 steps are the first of two training runs of that stage (10.40 %; the other run gave 10.35 %), and the smooth loss
of the second 6000 was chosen among four (the hard cap continued reached 10.24 % but with more false alarms next to wires than the checks
allow; adding a soft count of wrong pixels, or a logarithmic cap, was worse). Repeating the second 6000 steps twice with other data
orders gave 10.24 and 10.27 % (shipped: 10.26 %), so the number is not a lucky run; the benchmark below is independent of these choices. 
The desktop TensorRT engine with the package's kernels and this file agrees: **10.98 → 10.25 %** against
`f7_refine_r24c2w.frf` (−0.74 [−0.89, −0.59]), every detection check better, false alarms next to wires within the tolerance; the CUDA
kernels reproduce PyTorch (10.263 vs 10.261 %).

Real flight (nxt3), with the shipped engine's offset reproduced for both files: floor at 6-8 / 8-12 m 4.94 / 10.35 % off by
more than 10 % (`f7_refine_r24c2w.frf` 6.04 / 12.17 %), walls 4.93 / 4.05 % (4.72 / 3.59 %; without the offset the round-24 file gives
5.00 / 4.08 %), median wall error at 8-12 m 2.42 % (2.48 %), frame-to-frame noise 3.13 / 3.95 % (3.18 / 4.00 %), wall roughness 1.39 %
(1.44 %). The flight's wall and floor references disagree on the overall bias (against them the walls read too near and the floor
too far, while the development sets, which have exact truth, show these weights unbiased: −0.04 % against +0.35 %), so removing the
engine's far bias costs the walls a little and helps the floor much more.

Benchmarks (one disclosed pass, five sets, network in PyTorch, the shipped engine's offset reproduced for both files), the four
general sets pooled, 8-12 m off by more than 10 %: **6.84 → 6.51 %** against `f7_refine_r24c2w.frf` (−0.33 [−0.40, −0.27]; round 24's
own pass of it without the offset: 6.78 %), 4-8 m 3.78 → 3.57 %, 12-20 m 11.71 → 11.31 %, median range error 2.10 → 2.02 %, range bias
+0.30 → −0.11 %; the wire set 9.22 → 8.47 %; thin / wire detection better (+0.4 to +0.6 points) and fewer false alarms next to wires
(−0.27 / −0.29 points on the two Tartan sets).

GPU time: the same head and kernels as `f7_refine_r24c2w.frf` (the rule's protection test adds 8 instructions to the smoothing kernel
and no measurable time on the desktop), and the board agrees: **39.37 ms per set on the Orin NX, measured on 2026-12-08**
(`f7_refine_r24c2w.frf` 39.36 ms, the network alone 36.76 ms; the 25 Hz budget is 40 ms). At ROS level the node keeps 25.0 clouds per
second with none skipped at 25 Hz in, 48 ms from the images to the cloud, and delivers 25.5 clouds per second at 30 Hz in.

**`models/f7_refine_r25_fast.frf` (round 25):** the same changes (12 000 steps: the hard cap, then the smooth one) applied to
`f7_refine_r24_fast.frf` (16-channel encoder, 16-wide one-layer head), with the same GPU work: 39.09 ms per set on the Orin NX (measured on 2026-12-08; the estimate had been 38.7-38.9; keep
`disp_offset` off with it too). Development sets with the shipped engine's offset reproduced, 8-12 m: 11.55 % (`f7_refine_r24_fast.frf`)
→ **10.83 %**, more accurate than round 24's default `f7_refine_r24c2w.frf` (11.02 %; −0.19 [−0.32, −0.07]) at 0.27 ms less GPU time
per set, with every detection check better and the false alarms next to wires unchanged (the median range error is 0.05 points higher:
2.02 against 1.98 %); desktop TensorRT engine 10.82 % against 10.98 % (−0.16 [−0.29, −0.04]). A second run of the last 6000 steps gave
10.86 %. On the five benchmarks (one pass, same offset) it equals `f7_refine_r24c2w.frf` at 8-12 m (6.80 against 6.84 %, four
general sets pooled), is better at 4-8 m (3.69 against 3.78 %) and less accurate at 12-20 m (12.07 against 11.71 %; reliable across
frames, not across scenes), with a median range error of 2.12 against 2.10 %, better detection and fewer false alarms next to wires.
Real flight (nxt3), the shipped engine's offset reproduced: walls at 6-8 / 8-12 m 5.19 / 4.22 % off by more than 10 %, floor 5.07 / 10.45 %,
frame-to-frame noise 3.14 / 3.97 %, wall roughness 1.46 %: equal to `f7_refine_r24_fast.frf` (5.23 / 4.21 %, 5.08 / 10.68 %, 3.15 / 3.97 %,
1.45 %; replayed without the offset) and a little behind `f7_refine_r25.frf` on walls (4.93 / 4.05 %). `refine_model: "f7_refine_r25_fast.frf"` when GPU time matters more than
the extra accuracy of `f7_refine_r25.frf`. Since round 26 `f7_refine_r26_fast.frf` (below; the shipped default since 2026-12-08) is both cheaper (38.78 ms) and more accurate in range
(development sets 9.99 %); on the benchmarks its thin / wire detection ties this file's, its line / pasted-wire detection is
0.25 / 0.32 points lower.

Round 25 also tried, without gain: training through the smoothing (more accurate on the development sets but noisier frame to frame
on the real flight), averaged weights of several runs, stronger image augmentation, offsets centred on the Orin's value, a capped loss
in pixels instead of relative to the range, extra weight on far pixels, blocking "nearer" corrections on the far side of edges,
a soft count of wrong pixels or a logarithmic cap in the loss, training `f7_refine_r25.frf` for 18 000 steps (the range improves a
little more, 10.26 → 10.17 %, but the false alarms next to wires then exceed the checks' tolerance; leaving the loss uncapped next to
thin structures brings them below round 24's level, at the cost of 0.25 points of thin-structure detection and of that range gain),
and training the fast file for 18 000 steps (no change: 10.83 %).

**Round 26: the stage on a coarser grid (`models/f7_refine_r26_fast.frf`, `models/f7_refine_r26_min.frf`) and measured times.** The
stage's correction is smooth: computed on a quarter of the pixels and spread by the correction smoothing, it keeps all but 0.07 of the
5.25 points the stage gains on the development sets (a test without training). Round 26 therefore moves the stage's two expensive
parts, the per-pixel cosines and the head, to a coarser grid and trains the stage in that form; the correction smoothing and the
"no change towards farther" rule stay at full resolution, unchanged. Two files are shipped; since 2026-12-08 `f7_refine_r26_fast.frf`
is the default of the shipped configs (before: `f7_refine_r25.frf`).

- **`f7_refine_r26_fast.frf`, a 2 × 1 block head (the shipped default).** The cosines are computed on every second row only. The head
  works on the 112 × 288 grid of 2 × 1 pixel blocks (two 3 × 3 layers, 32 wide, the second dilated by (1, 2)): for each block it reads
  the upper pixel's evidence and the disparity difference to the lower pixel, and gives a correction and a gate for both pixels.
  17 668 weights.
- **`f7_refine_r26_min.frf`, the same half-row evidence with the head on a 2 × 2 grid (minimum time).** 112 × 144 cells: the first
  3 × 3 layer (16 wide) reads the records of the two evidence pixels of each cell, the second (32 wide) follows; a correction and a
  gate for all four pixels of the cell. 13 176 weights.

Both need the kernels of round 26 (`src/fine_refine_lat.cu`, a second source file of the same library, and weights-file version 4:
the version-3 layout with the block steps, the head form and the dilation in its extension floats). Builds of the package before
round 26 refuse version-4 files with a clear message, every earlier file gives bit-identical outputs with the new build (46 of 46
models; all 35 earlier kernels keep their machine code), and exporter and library belong together: export round-26 checkpoints only
with this version's `scripts/export_refine.py`.

**GPU time, measured on the Orin NX** (2026-12-08; `depth_offline` on the 8 synthetic sets, the last one 300 times, the whole GPU path
in one CUDA graph, shipped engine, GPU clock 612 MHz; median per set, mean of two rounds that differ by at most 0.04 ms; kernels timed
one by one on the package's compiled objects). Until this measurement the times of every file after round 23 were extrapolations from
the desktop; they held to 0.15 ms except for the one-layer fast head (0.15-0.35 ms slower on the board than estimated).

| weights | GPU time per set | the stage | feature / head / smoothing kernel |
|---|---|---|---|
| none (the network alone) | 36.76 ms | | |
| `f7_refine_r26_fast.frf` (default) | **38.78 ms** | 2.02 ms | 0.84 / 0.82 / 0.37 ms |
| `f7_refine_r25.frf` (default until 2026-12-08) | 39.37 ms | 2.61 ms | 1.37 / 0.87 / 0.35 ms |
| `f7_refine_r26_min.frf` | **38.47 ms** | 1.71 ms | 0.85 / 0.49 / 0.36 ms |
| `f7_refine_r25_fast.frf` | 39.09 ms | 2.33 ms | 1.36 / 0.59 / 0.36 ms |
| `f7_refine_r24c2w.frf` | 39.36 ms | 2.60 ms | 1.37 / 0.87 / 0.36 ms |
| `f7_refine_r24.frf` | 39.33 ms | 2.57 ms | 1.36 / 0.84 / 0.36 ms |
| `f7_refine_r24_fast.frf` | 39.07 ms | 2.31 ms | 1.36 / 0.59 / 0.36 ms |
| `f7_refine_r24c2.frf` | 39.20 ms | 2.44 ms | 1.37 / 0.69 / 0.36 ms |
| `f7_refine.frf` (round 23) | 39.52 ms | 2.76 ms | 1.55 / 0.84 / 0.37 ms |

Halving the cosine rows saves 0.53 ms and halving the head positions 0.37 ms; the 2 × 2 head grid costs the same as the 2 × 1 block
head of equal width. At ROS level (node + test publisher, 800 clouds per run) all three of `f7_refine_r25.frf`, `f7_refine_r26_fast.frf`
and `f7_refine_r26_min.frf` keep 25.0 clouds per second with none skipped at 25 Hz in (48 / 47 / 47 ms from the images to the cloud,
46 ms without the stage) and deliver 25.5 / 25.9 / 26.1 clouds per second at 30 Hz in (27.3 without the stage).

**Accuracy of `f7_refine_r26_fast.frf`.** Development sets with the shipped engine's offset reproduced, pixels off by more than 10 % at
8-12 m: 10.26 % (`f7_refine_r25.frf`) → **9.99 %** (−0.27 points [−0.38, −0.18]; drone-equivalent 11.08 → 10.79 %), 4-8 m 6.37 → 6.26 %,
12-20 m 15.13 → 14.63 %, median range error 1.87 → 1.75 %, range bias 0.00 %; false alarms next to wires fewer (−0.14 / −0.14 / −0.16
points on the three sets), page metric equal. **Thin / wire / line detection is lower than with `f7_refine_r25.frf`** (thin −0.24 /
−0.38 / −0.28 points on the three sets, wire −0.23 / −0.31 / −0.26, line −0.13 / −0.28 / −0.14; reliable), though still 0.4 points
above round 24's default; for this reason round 26 first kept `f7_refine_r25.frf` as the default. By true range the difference is about the same from the nearest
pixels to 12 m (thin −0.37 / −0.34 / −0.17 / −0.33 points below 3 m / at 3-5 / 5-8 / 8-12 m, the three sets pooled; 86.20 → 85.90 % of
all thin-structure pixels), so it is not a far-range effect, and the false alarms next to thin structures are fewer at every range
(−0.44 points below 3 m, −0.06 to −0.18 beyond). Against the fast file of round 25 (10.83 %) it is 0.84 points
better at 0.31 ms less. The CUDA kernels reproduce PyTorch (9.985 vs 9.989 %); the desktop TensorRT engine with the package's kernels
agrees: 10.98 % (`f7_refine_r24c2w.frf`) → 9.98 % (−1.00 [−1.22, −0.81]), every check against round 24 passing. Benchmarks (one
disclosed pass, five sets, the shipped engine's offset reproduced), four general sets pooled, 8-12 m: 6.51 % (`f7_refine_r25.frf`) → **6.27 %**
(−0.24 [−0.29, −0.18]), 4-8 m 3.57 → 3.48 %, 12-20 m 11.31 → 10.83 %, median range error 2.02 → 1.95 %, the wire set 8.47 → 8.20 %;
false alarms next to wires fewer (−0.14 / −0.26 points on the two Tartan sets); thin detection −0.18 / −0.28 points, wire detection
−0.28 on the wire set (tie on the test set), pasted wires −0.39. Against `f7_refine_r25_fast.frf` (6.80 %) −0.53 points at 8-12 m and
−1.25 at 12-20 m, thin / wire detection tied. Real flight (nxt3, the offset reproduced): walls at 6-8 / 8-12 m 4.51 / 3.83 % off by
more than 10 % (`f7_refine_r25.frf` 4.93 / 4.05 %), floor 4.60 / 9.52 % (4.94 / 10.35 %), median wall error at 8-12 m 2.32 % (2.42 %),
frame-to-frame noise 3.09 / 3.88 % (3.13 / 3.95 %), wall roughness 1.27 % (1.39 %): better on every row.

**Accuracy of `f7_refine_r26_min.frf`.** Development sets, same conditions, 8-12 m: **10.18 %** (a tie with `f7_refine_r25.frf`: −0.09
points [−0.16, −0.01] across frames, [−0.18, +0.01] across scenes), 4-8 m 6.40 % (`f7_refine_r25.frf` 6.37 %), 12-20 m 14.92 % (−0.22),
median range error 1.76 %; false alarms next to wires fewer (−0.12 / −0.13 / −0.14 points). Thin / wire / line detection is 0.2-0.5
points lower than with `f7_refine_r25.frf` (thin −0.40 / −0.50 / −0.41, wire −0.34 / −0.43 / −0.36), 0.3 above round 24's default on thin detection; by true range thin
−0.40 / −0.43 / −0.40 / −0.64 points below 3 m / at 3-5 / 5-8 / 8-12 m (86.20 → 85.76 % of all thin-structure pixels). CUDA kernels
10.176 vs PyTorch 10.175 %; desktop TensorRT engine 10.98 → 10.17 % (−0.82 [−1.00, −0.64]), every check against round 24 passing.
Benchmarks (one disclosed pass), four general sets pooled, 8-12 m: 6.51 → **6.33 %** (−0.17 [−0.23, −0.12]), 4-8 m 3.50 %, 12-20 m
10.91 %, median range error 1.96 %, the wire set 8.40 % (tie); false alarms next to wires fewer (−0.09 / −0.19); thin detection
−0.40 / −0.49 points, wire detection −0.35 / −0.26. Real flight: walls 4.57 / 3.88 %, floor 4.38 / 9.09 % (the best floor of the
shipped files), median wall error 2.34 %, noise 3.06 / 3.84 %, wall roughness 1.21 %: better than `f7_refine_r25.frf` on every row.

Which file: the shipped configs use `f7_refine_r26_fast.frf` (since 2026-12-08): the best range accuracy of the shipped files, a real
flight better than with `f7_refine_r25.frf` on every row, fewer false alarms next to wires, and 0.59 ms less GPU time than
`f7_refine_r25.frf`, for 0.2-0.4 points of thin / wire detection on the development sets (on the benchmarks thin / wire detection
−0.2 to −0.3 points, pasted wires −0.39). `refine_model: "f7_refine_r25.frf"` keeps the best thin-structure and cable detection (the one check of this project's default
rule that the two round-26 files do not pass); `refine_model: "f7_refine_r26_min.frf"` gives the lowest GPU time (0.31 ms under the
default, 0.90 ms under `f7_refine_r25.frf`) at the range accuracy of `f7_refine_r25.frf` or better, for 0.3-0.5 points of detection.
Keep `disp_offset` off with all three, as with the round-25 files.

How they were made, and what was chosen where: both continue the training of `f7_refine_r25.frf` (same loss, learning rate 3e-4, stages of 6000
steps) after the change of form; `f7_refine_r26_min.frf` after 24 000 further steps, `f7_refine_r26_fast.frf` after 48 000 (block head
16 / 32, widened to 32 / 32 without changing its function, then the dilation), and in the last stage of each the loss is left uncapped
in the ring of pixels around thin structures, which lowers the false alarms there. Forms and settings were chosen on the development
sets and by the real flight (coarser head grids fly better: less frame-to-frame noise and a flatter floor); the benchmarks were run
once, after the choice. Run-to-run variation: the last stage of `f7_refine_r26_fast.frf` repeated with other data gave 9.96 % and,
one stage later, 9.93 % (shipped: 9.99 %), with every check against round 24 passing each time; the last stage of
`f7_refine_r26_min.frf` gave 10.15-10.18 % in four runs, of which two (the shipped one among them) pass the check of the
Unreal-scene page metric against round 24 and two miss it by 0.001-0.009 points: that file sits on the tolerance of that check.

Round 26 also tried, without gain: computing the correction on a sub-lattice and filling the gaps with the correction smoothing
(more accurate on the development sets when trained through the smoothing, but noisier on the real flight, as in rounds 23 and 25);
blocks of four rows (too coarse) and a 2 × 2 block head with quarter evidence (less accurate than the two shipped forms); block
heads that keep the full cosines (no time gain on the board: 39.3-39.4 ms); a second pass of the stage, quantile losses and a 3 × 3
smoothing window (gains on the TartanAir sets paid on the Unreal and OmniHouse sets); extra weight on thin-structure pixels, an
uncapped loss in the band around all depth edges and other values of the rule's protection fraction (all move along one trade
between thin detection, false alarms next to wires and the Unreal page metric, none brings a coarse-grid file to the cable detection
of `f7_refine_r25.frf`); a dense head with a dilated second layer at the cost of `f7_refine_r25.frf` (10.03 % at 39.40 ms with its cable
detection, but on the tolerance of the Unreal page check; one training stage later 9.96-9.97 % on the three paths and inside that
tolerance, but then 0.08 points under `f7_refine_r25.frf` on pasted-wire detection through the desktop engine: neither is shipped, each of
the four runs of this form sits on or over the tolerance of one check); 6000 more steps of `f7_refine_r25.frf` itself (10.22 %: under the
0.05 points the project's rule for a new default asks); each block's evidence at its nearer, farther or alternating pixel instead of the upper one
(thin detection +0.03 to +0.13 points, a third of the gap at most, for −0.10 of range accuracy); weight averages of repeated runs (each lands on the mean of its
members); the dense head of `f7_refine_r25.frf` on cosines from every second row only (cable detection unchanged, which shows that the
head's grid and not the evidence carries it, but 0.2 points of range accuracy lost that training does not recover); and a small
full-resolution correction stage after the block head, which does not bring the cable detection back (ties; fed with the depth
differences to the neighbouring pixels it is worse on every row; without them it gains 0.09 points of range accuracy, 9.89 %, in
PyTorch, for which no kernel exists yet).

**Round-24 default `models/f7_refine_r24c2w.frf`:** the same 16-channel encoder without the guard, with a **two-layer 3 × 3 head that is 16
wide in the first layer and 32 wide in the second** (a 5 × 5 receptive field; 8 700 multiply-adds per pixel against 7 100 for the one-layer
head of `f7_refine_r24.frf`). Development sets, 8-12 m: **10.88 %** (`f7_refine_r24.frf` 11.18 %, round 23 11.37 %; drone-equivalent
12.07 → 11.76 %), better at 4-8 m and 12-20 m too; thin / wire / line detection and false alarms next to wires equal or better. These
weights are the best of four training runs of this head (the other three reached 10.95-11.13 %, mean of the four 11.00 %, and two of them
lost 0.06-0.08 points of thin / wire detection), so part of the gain is run-to-run variation. On the five benchmarks (test sets: one
disclosed pass, nothing chosen on them) the file beats `f7_refine_r24.frf` at 8-12 m on four sets and ties on OmniHouse (the four
general sets pooled: 6.98 → 6.78 % off by more than 10 %; round 23 7.04 %, network alone 9.24 %), and also at 4-8 m (3.78 → 3.72 %) and 12-20 m
(12.26 → 11.67 %); thin / wire / line detection and false alarms next to wires tie. The
desktop TensorRT engine + CUDA path agrees (11.35 → 10.98 % against `f7_refine_r24.frf`, every detection check equal or better), and the
CUDA kernels reproduce PyTorch to 0.001 points. Real flight (nxt3): walls at 6-8 / 8-12 m 5.0 / 4.1 % off by more than 10 %
(`f7_refine_r24.frf` 5.1 / 4.1 %, round 23 5.1 / 4.3 %), floor at 6-8 / 8-12 m 5.0 / 10.6 % (5.2 / 11.1 %), frame-to-frame noise equal.
GPU time: desktop 0.205 ms per set against 0.191 for `f7_refine_r24.frf`, measured on the Orin NX on 2026-12-08 at 39.36 ms per set against 39.33
(the 25 Hz budget is 40 ms and the round-23 weights measure 39.5 ms with 25.0 Hz out). Round 24 also tried heads that are
more accurate still but over that budget (two 3 × 3 layers 32 wide: 10.70-11.03 % over four training runs, about 40.1-40.4 ms per set),
7 × 7 receptive fields (dilated or three layers), which lost thin-structure detection, distillation from the 32-wide heads (no gain, from
scratch or as a fine-tune) and 6000 more training steps (0.03 points: not worth a new file). The file is a version-2 weights file: builds older
than round 24's generalised two-layer head refuse it with a clear error.

**Option `models/f7_refine_r24c2.frf`:** the same 16-channel encoder without the guard, with a **two-layer 3 × 3 head** (16 wide; a 5 × 5
receptive field at less GPU work than the 32-wide one-layer head). Development sets, 8-12 m: **11.03 %** (`f7_refine_r24.frf` 11.18 %;
drone-equivalent 12.07 → 11.92 %; the desktop TensorRT engine + CUDA path agrees: 11.35 → 11.15 %). Real flight: walls at 6-8 / 8-12 m
4.9 / 4.1 % off by more than 10 % (`f7_refine_r24.frf` 5.1 / 4.1 %), floor at 8-12 m 10.4 % (11.1 %), frame-to-frame noise equal. GPU
time: desktop 0.178 ms against 0.191 per set, 39.20 ms per set on the Orin NX (measured on 2026-12-08: 0.13 ms less). It is not the default because
thin / wire / line detection on the development sets is 0.05-0.1 points lower than with `f7_refine_r24.frf` (still 0.1-0.2 points above
round 23), and a second training run of the same architecture reached only 11.22 %: part of its gain is run-to-run variation.

`refine_model: ""` turns it off: the pipeline and its output are then exactly those without the stage. New weights:
`python3 scripts/export_refine.py net.pt models/f7_refine.frf --smooth 2,1.5,0.1,0.3` (needs PyTorch; `f7_refine_r25.frf` and the round-26 files were written with `--smooth 2,1.5,0.1,0.3 --guard 0,3,3 --prot 0.75`; the exporter takes the stage's form from the checkpoint and writes a version-4 file for the coarse-grid forms). `depth_offline --refine-model ...
--refine-debug --dump disp_net,disp_ref` writes the disparity before / after the stage; `--stage-timing` times it.

**Engine offset (`disp_offset`, off).** TensorRT builds of the network read the disparity slightly low against the network itself: the
shipped Orin engine by 0.0165 grid px (+0.9 % range at 10 m, constant over 2-20 m), an FP16 engine by about 0.011 px. `disp_offset: 0.0165`
adds it back for the shipped engine: the range bias disappears and, with the refinement stage, 0.2 points fewer pixels are off by more
than 10 % at 8-12 m, but false alarms next to wires rise by 0.07 points (the bias was hiding some), so it is not on by default. The value
belongs to one engine build only. Keep it off with the round-25 weights (`f7_refine_r25.frf`, `f7_refine_r25_fast.frf`): they were trained with the offset
and remove it themselves (adding it as well would move the range too near).

### Protection mask (round 30; part of `refine4`, optional in `refine`)

The refinement stage never moves a pixel near a depth edge towards farther (the 5 × 9 window rule in the smoothing kernel). The rule
keeps wires, poles and branches, which a correction would otherwise erase, but most of the corrections it blocks are good ones at
ordinary object borders: with the rule off the stage is better everywhere except on thin structures. `protect_model:
"f7_protect_r30.fpd"` restricts the rule to the pixels a small network marks as near a thin structure.

The network (`src/fine_refine.cu`, `frf_det_kernel`; 5 layers, 8 channels, 3 × 3 convolutions with dilations 1, 2, 4, 1 and a 1 × 1
output, 2633 weights, receptive field 17 px) reads the network's disparity relative to the rule's window and to a 15 × 15 window, its
logarithm, the rule's candidate test, the confidence and visibility outputs, the lens mask and the left image (2 × 2 sub-pixels). It
was trained on the stage's training data to predict a thin structure of the ground truth within 2 px of a candidate pixel; the
threshold 0.10 favours keeping protection (recall first). It runs only on the 16 × 32 tiles that contain a candidate pixel, on its own
CUDA stream while the stage's network runs, and the stage's smoothing kernel waits for it.

Measured on the Orin NX (`depth_offline`, median GPU time per set, 2026-12-13, mixed-precision engine `t6s` of round 27):

| configuration | GPU per set | wrong > 10 %, 0.3-7 m | wrong > 10 %, 8-12 m |
|---|---|---|---|
| stage `f7_refine_r28_xsm65_p1.frf` (one pass) | 37.09 ms | 4.945 % | 9.722 % |
| ... + `protect_model: "f7_protect_r30.fpd"` | 37.78 ms | 4.880 % | 9.544 % |

(Board-engine outputs on the synthetic and TartanAir check sets; a replicate mask trained with another data seed gives the same numbers within
0.01 points.) No check set's thin, wire or line detection, false alarms next to wires or overall share of wrong pixels got reliably
worse; on the flight recordings walls, floors and noise are unchanged. `scripts/export_protect.py` converts a detector checkpoint to the `.fpd` file.

The detector is tied to the rule it was trained with (deg 0.3, prot 0.65, 5 × 9 window; written in the `.fpd` header). The node stops
at startup with a message when `refine_model` has another rule (for example `f7_refine_r26_fast.frf`, prot 0.75): there set
`protect_model: ""`. A damaged `.fpd` (weights that are not finite numbers) is refused, and where the detector's output is not a number
the full rule applies.

## Tools

| | |
|---|---|
| `scripts/download_models.py` | checks the network files and provides the engines: the shipped Orin engines where they load, else it builds them (called by the swarm-nxt playbook) |
| `scripts/build_engine.py` | builds an engine. No argument: network `f8` at twice the column rate (`f8_b224_s2d_c20.plan`); `--columns 1` (`f8_b224_s2d.plan`), `--scope t6s` (`f8_b224_s2d_t6s.plan`, mode `refine4`), `--network f7`, `--precision mixed` (default) or `fp16`, `--force`. A mixed build that TensorRT aborts is tried again in a new process with the timings it left (`--attempts`) |
| `scripts/obstacle_check.sh <recording> <cloud dir>` | a depth configuration on a recorded obstacle, counted the way the map builder works: see [Checking an obstacle recording](#checking-an-obstacle-recording) |
| `scripts/make_body_masks.py` | body masks of a drone from a flight recording |
| `scripts/export_refine.py` | trained refinement checkpoint -> `.frf` weights file for `refine_model` |
| `scripts/export_protect.py` | trained protection-detector checkpoint -> `.fpd` weights file |
| `scripts/export_side.py` | trained side-choice checkpoint -> `.fsc` weights file of refinement 4 (with the settings of the mode) |
| `ros2 run depth_estimation_ros2 depth_offline ...` | the node's pipeline on image files, without ROS: writes range / state / trust / cloud as raw arrays, `--iters N --stage-timing` times every stage; `--mode f7\|refine\|refine4 --models <models folder>` = the node's modes (give the engine with `--engine`); `--columns 2` and `--safe-fill 8` = the node's default column rate and safe cloud (both off unless given) |
| `ros2 run depth_estimation_ros2 fake_cameras c0.jpg c1.jpg c2.jpg c3.jpg --rate 30` | publishes image files as the four camera topics, for bench tests |

## How it works

```
4 fisheye JPEGs ─► decode ─► blur σ 0.7 px + resample to "sphere pieces"            CPU, 4 threads
                            (equirectangular crops 208° × 120° at 4.4 px/deg,
                             body frame, lens circle and body mask in the alpha)
                 ─► rectify the 4 neighbouring pairs on spherical epipolar grids     CUDA (texture unit), 448 × 576 per image
                 ─► F7 network, 4 left-reference runs                                TensorRT, FP16 + INT8
                 ─► head: sub-pixel disparity, occlusion, confidence                 CUDA, 224 × 288 per run
                 ─► right-reference results by a 1-D warp (+ row snap)               CUDA
                 ─► merge of the 8 runs into a 264 × 264 window per camera           CUDA: inverse range, trust, coverage fill
                 ─► points = camera centre + ray × range, trust and range filter     CPU
```

The view is fixed to the body (no gravity levelling): rows span elevations −52° .. +68°, so the propeller guard stays below the
window. Trust is the product of the network's confidence and visibility; it is low at occlusion borders, on textureless or
saturated surfaces and where the two matching directions disagree.

## What was verified

All of this is reproducible with `depth_offline` and `fake_cameras`.

Against the research implementation the network was developed and benchmarked with (PyTorch, FP32), on two kinds of data: six
four-camera sets of a real flight of nxt3, and eight synthetic four-camera sets rendered through the nxt3 lens model with known depth.

| Check | Result |
|---|---|
| Fisheye → piece lookup tables (C++ vs Python), nxt3, all four cameras | identical (0 of 1.9 million entries differ) |
| Pieces made on the GPU vs the Python pipeline (real frames) | same valid pixels; colour values differ by 0.09 levels on average, at most 3 |
| Depth from a desktop FP16 engine vs PyTorch FP32 | range off by more than 10 % on 0.16 % (real) / 0.67 % (synthetic) of the pixels; trust ≥ 0.9 decisions agree on 98.7 % / 99.8 % |
| Depth on the Orin NX with the shipped engine, synthetic sets vs true depth | 3.10 % of the pixels off by more than 10 % (PyTorch FP32: 2.81 %); with trust ≥ 0.9, 2.20 % of the 93.8 % kept |
| Engine rebuilt on the Orin with `build_engine.py` (warm timing cache) vs the shipped engine | identical output |
| CUDA-graph replay vs launching the stages one by one; GPU vs earlier GPU preprocessing versions | bit-identical output |
| `make_body_masks.py` on the 300 flight sets the nxt3 masks were made from | identical masks (0 pixels differ) |
| ROS node on the Orin NX, test publisher at 30 Hz, 1000 clouds | 26.9 Hz, no errors; at 25 Hz: 25.0 Hz, no set skipped |
| Raw image input (`bgr8`, `rgb8`, `mono8`) and per-camera clouds | working (desktop) |
| `get_camera_info` | camera centres and azimuths of the calibration, z axis 8° up |
| Clean build with `--symlink-install` and no CUDA on `PATH` (as swarm-nxt's `drone_build.sh`) | builds (Orin NX, 50 s); an engine added after the build is found |
| Calibration lookup in `~/vio_calib/current` with the VIO's lens terms; missing calibration / engine | calibration and lens terms taken from `~/vio_calib/current`; clear error naming the missing file otherwise; `download_models.py` installs the shipped engine after a load check |
| Fine refinement stage (CUDA) vs its PyTorch reference, 30 development frames | same pixels refined (0 differ); disparity within 5e-3 px at the 99.9th percentile; development-set error rates equal to 0.001 points |
| Stage off (`refine_model: ""`) and `disp_offset: 0`: outputs vs the package before round 23 | bit-identical (44 of 44 output files of the 11 desktop test sets) |
| Stage on, CUDA-graph replay vs launching the stages one by one | bit-identical |
| Stage on the Orin NX with the shipped engine, development sets through `depth_offline --pieces-list` | 8-12 m pixels off by more than 10 % 16.2 → 11.9 %; all detection / false-alarm checks pass |
| ROS node on the Orin NX with the stage, test publisher at 25 Hz / 30 Hz, 300 clouds each | 25.0 Hz out (none skipped, 48 ms image → cloud) / 25.4 Hz out |
| Round-24 weights `f7_refine_r24.frf` (CUDA) vs their PyTorch reference, development sets (desktop) | error rates equal to 0.0001 points |
| 16-wide heads added to the kernels: 32-wide behaviour unchanged (desktop) | identical machine code for every earlier kernel (sm_87, sm_120); 44 of 44 output files and 210 runs of the round-23 weights byte-identical |
| Two-layer (ctx2) head and aggregated cues added to the kernels: earlier models unchanged (desktop) | identical machine code for every earlier kernel; earlier models' outputs byte-identical (DEV frames and 44 of 44 package files) |
| `f7_refine_r24c2.frf` (CUDA) vs its PyTorch reference, development sets (desktop) | error rates equal to 0.004 points |
| Generalised two-layer head (16/32, 24/16, 32/16, 24/24, dilated, three layers) added to the kernels: earlier models unchanged (desktop) | identical machine code for every earlier kernel (sm_87, sm_120); 27 earlier models byte-identical on 30 DEV frames; 44 of 44 package files identical; older builds refuse the new files |
| `f7_refine_r24c2w.frf` (CUDA) vs its PyTorch reference, development sets (desktop) | error rates equal to 0.001 points; same pixels refined |
| `f7_refine_r24c2w.frf` with the desktop TensorRT engine vs `f7_refine_r24.frf`, development sets | 8-12 m pixels off by more than 10 % 11.35 → 10.98 %; every detection / false-alarm check equal or better |
| `f7_refine_r24c2w.frf` on the five benchmarks (PyTorch, one disclosed pass) vs `f7_refine_r24.frf` | four general sets pooled, 8-12 m off by more than 10 % 6.98 → 6.78 % [-0.25, -0.16]; 4-8 m and 12-20 m better; detection and false alarms tie |
| Edge-rule protection (weights-file version 3) added to the kernels: earlier files unchanged (desktop) | identical machine code for 31 of 35 kernels (sm_87, sm_120; the 4 smoothing kernels gain the test); 9 earlier models byte-identical on 30 development frames x 5 smoothing settings; the exporter writes earlier files byte-identical; builds before round 25 refuse version-3 files |
| `f7_refine_r25.frf` (CUDA) vs its PyTorch reference (desktop) | the protection releases exactly the predicted pixels (0 differ on 30 development frames, both smoothing kernels); development-set error rates equal to 0.003 points (10.263 vs 10.261 %) |
| `f7_refine_r25.frf` with the desktop TensorRT engine vs `f7_refine_r24c2w.frf`, development sets | 8-12 m pixels off by more than 10 % 10.98 → 10.25 % [-0.89, -0.59]; every detection check better; false alarms next to wires within the tolerance |
| `f7_refine_r25.frf` on the five benchmarks (PyTorch, the shipped engine's offset reproduced, one disclosed pass) vs `f7_refine_r24c2w.frf` (same offset) | four general sets pooled, 8-12 m off by more than 10 % 6.84 → 6.51 % [-0.40, -0.27] (6.78 % for round 24's pass without the offset); 4-8 m and 12-20 m better; detection better, false alarms next to wires fewer |
| `f7_refine_r25.frf` on the real flight (nxt3), the shipped engine's offset reproduced, vs `f7_refine_r24c2w.frf` | floor 6-8 / 8-12 m 4.94 / 10.35 % off by more than 10 % (6.04 / 12.17 %), walls 4.93 / 4.05 % (4.72 / 3.59 %), noise 3.13 / 3.95 % (3.18 / 4.00 %) |
| `f7_refine_r25_fast.frf` vs `f7_refine_r24c2w.frf`: development sets with the shipped engine's offset reproduced (CUDA), the desktop TensorRT engine, the five benchmarks (one disclosed pass), the real flight (nxt3, same offset) | development sets 8-12 m 11.02 → 10.83 % [-0.32, -0.07], engine 10.98 → 10.82 % [-0.29, -0.04], at 0.27 ms less GPU time (measured on the Orin NX on 2026-12-08); every detection check better, false alarms next to wires unchanged; benchmarks 8-12 m 6.84 → 6.80 % (tie), 12-20 m 11.71 → 12.07 %, detection better; real flight: walls 6-8 / 8-12 m 5.19 / 4.22 % off by more than 10 %, floor 5.07 / 10.45 %, noise 3.14 / 3.97 %, equal to `f7_refine_r24_fast.frf` (5.23 / 4.21 %, 5.08 / 10.68 %, 3.15 / 3.97 %) |
| Every shipped weights file on the Orin NX (2026-12-08): `depth_offline`, 8 synthetic sets, the last one 300 times, two rounds; shipped engine, 612 MHz | GPU time per set: network alone 36.76 ms; `f7_refine_r25.frf` 39.37; `f7_refine_r26_fast.frf` 38.78; `f7_refine_r26_min.frf` 38.47; `f7_refine_r25_fast.frf` 39.09; `f7_refine_r24c2w.frf` 39.36; `f7_refine_r24.frf` 39.33; `f7_refine_r24_fast.frf` 39.07; `f7_refine_r24c2.frf` 39.20; `f7_refine.frf` 39.52 (the two rounds differ by at most 0.04 ms; a second run, with the package as installed, agrees within 0.03 ms for every file) |
| ROS node on the Orin NX with `f7_refine_r25.frf` / `f7_refine_r26_fast.frf` / `f7_refine_r26_min.frf`, test publisher at 25 Hz / 30 Hz, 800 clouds each (2026-12-08) | 25.0 Hz out with none skipped for all three (48 / 47 / 47 ms image → cloud; 46 ms without the stage) / 25.5, 25.9 and 26.1 Hz out (27.3 Hz without the stage); the 25 Hz runs repeated with the package as installed and the files selected by name in the drone's parameter file: the same; 5 minutes each (7500 clouds per file): 25.0 Hz out, none dropped, the node's GPU time unchanged from the first to the last report while the board warmed from 52 to 66 degC |
| Round-26 kernels (second source file `src/fine_refine_lat.cu`, weights-file version 4): earlier files unchanged (desktop) | identical machine code for all 35 earlier kernels (sm_87, sm_120); 46 of 46 earlier models bit-identical over 13 432 runs; the exporter writes earlier files byte-identical; builds before round 26 refuse version-4 files |
| Round-26 kernels on the Orin NX vs the desktop build, same inputs (the board's own dumps of a synthetic set, 16 weights files) | no pixel differs by more than 0.0003 px; the package builds on the board without a compiler warning |
| `f7_refine_r26_fast.frf` / `f7_refine_r26_min.frf` (CUDA) vs their PyTorch reference, development sets (desktop) | error rates equal to 0.004 / 0.001 points (9.985 vs 9.989 %; 10.176 vs 10.175 %) |
| `f7_refine_r26_fast.frf` / `f7_refine_r26_min.frf` with the desktop TensorRT engine vs `f7_refine_r24c2w.frf`, development sets | 8-12 m pixels off by more than 10 % 10.98 → 9.98 % [-1.22, -0.81] / 10.17 % [-1.00, -0.64]; every check against round 24 passes |
| `f7_refine_r26_fast.frf` / `f7_refine_r26_min.frf` on the five benchmarks (PyTorch, the shipped engine's offset reproduced, one disclosed pass each) vs `f7_refine_r25.frf` | four general sets pooled, 8-12 m off by more than 10 % 6.51 → 6.27 % [-0.29, -0.18] / 6.33 % [-0.23, -0.12]; 4-8 m and 12-20 m better; fewer false alarms next to wires; thin / wire detection 0.2-0.3 / 0.3-0.5 points lower |
| `f7_refine_r26_fast.frf` / `f7_refine_r26_min.frf` on the real flight (nxt3), the shipped engine's offset reproduced, vs `f7_refine_r25.frf` | walls 6-8 / 8-12 m 4.51 / 3.83 % and 4.57 / 3.88 % off by more than 10 % (4.93 / 4.05 %), floor 4.60 / 9.52 % and 4.38 / 9.09 % (4.94 / 10.35 %), noise 3.09 / 3.88 % and 3.06 / 3.84 % (3.13 / 3.95 %) |
| Depth modes (2026-12-18): `f7` / `refine` outputs vs the previous version of the package (desktop, 8 synthetic sets) | bit-identical (32 / 32 output files each); so are round 30's stage + protection mask vs its own build |
| `refine4` (CUDA) vs its research implementation (PyTorch) on the same inputs, 2 synthetic sets | head 6e-6 px; protection detector: the same mask at the pixels the rule and the veto read (differences only next to the sky, from the test's emulation of the engine offset); side choice: the same decision at all 35 770 listed pixels; second pass 1.1e-5 px; band-stop 1e-6 px; window lookup as close as the deployed lookup |
| `refine4` on the Orin NX, development sets (board engine `t6s`), vs `refine` (shipped engine) | pixels off by more than 10 %: 0.3-7 m 4.72 vs 5.13 %, 8-12 m 9.14 vs 10.23 %; thin / wire / line detection better or equal on every set; no guard worse |
| GPU time per set on the Orin NX (`depth_offline`, 8 synthetic sets, the last one 300 times; 612 / 918 MHz) | `f7` 36.35 / 25.15 ms, `refine` 38.36 / 26.50 ms, `refine4` 43.08 / 29.78 ms |
| The node with `fake_cameras` at 25 Hz on the Orin NX (800 clouds) | `refine` 612 MHz: 25.0 Hz, none skipped, 47 ms images → cloud; `refine4` 612 MHz: 24.0 Hz (1 set in 25 skipped), 70 ms; `refine4` 918 MHz: 25.0 Hz, none skipped, 38 ms |
| Safe cloud (2026-12-20): off, outputs vs the package before it (desktop, the 57 sets of the box recording) | byte-identical (228 of 228 output files) |
| Safe cloud on, `f8`, desktop: the box recording through `scripts/obstacle_check.sh` | 36 of 2032 rays unstopped and 6 voxels freed → 0 and 0 (radius 6, 8 and 12; trust 0.7, 0.8 and 0.9); `f7`: 43 / 35 → 12 / 4 |
| Safe cloud rule on the research benchmarks (`f8`, PyTorch, every safe pixel counted as a point) | M3ED LiDAR: points too near 0.83 → 1.86 %, pixels off by more than 1 px 3.57 → 3.58 %, foreground with a point 70 → 85 %; held-out fleet recordings: foreground with a right point 71 → 88 %; pasted flat columns 2–3 cells wide: 83 → 88 % |
| The node with `fake_cameras` at 25 Hz on the Orin NX at 612 MHz, `safe_cloud:=true` (500 clouds) | 25.0 clouds per second, none skipped, GPU 38.0 ms per set (unchanged), cloud + publish 2.9 → 6.0 ms, 47 → 50 ms images → cloud |
| The node with `fake_cameras` at 25 Hz on the Orin NX at 612 MHz, `safe_cloud:=true`, `columns` 1 / 1.5 / 2 (500 clouds each, engines of the same input sizes) | 25.1 / 19.8 / 15.0 clouds per second; GPU 38.0 / 50.6 / 66.3 ms per set; images to cloud 53 / 85 / 100 ms |
| The Orin engines of `columns` 1.5 and 2 (mixed precision; the one of 2 is the shipped file, the weights of 1.5 are not shipped) on the 8 synthetic sets with truth, against the desktop FP16 engines of the same weights | pixels off by more than 10 %: 3.40 % (desktop 3.14 %) and 3.61 % (3.26 %), as for the standard engine (3.03 % against 2.75 %); inside 4 m right with trust 90.1 % (90.3 %) and 89.6 % (89.8 %) |
| `columns` 1 after the change | 57 / 57 clouds of the box recording byte-identical to before (mode `refine`, safe cloud on) |
| The whole box recording (2026-12-21: 117 sets, the 57 above and 60 hovering 2.3 m from the box; none used in training), mode `refine`, desktop engines, five configurations | the table of [Default configuration](#default-configuration): the default lets no ray through in any set by the recording's own, stricter test (`f7` 53 sets, `f8` 18, `f8` + safe cloud 2, columns 2 alone 2) and passes `scripts/obstacle_check.sh`, as do `f8` + safe cloud and columns 2 alone; `f7` and `f8` alone fail (51 and 6 voxels freed) |
| ... the box in the output, per pixel, against the recording's box model and motion-capture poses (2.3 m, 60 sets) | the white band the earlier default loses (right with trust on 68 % of its pixels, under half in 18 sets) is right with trust on 98 % with `f8` and on 100 % at columns 2; median range error on the box 1.9 / 1.8 / 1.4 cm (`f7` / `f8` / columns 2) |
| The three depth modes on the 60 sets at 2.3 m (`f7`, `f8`; standard column rate) | sets that let a ray through: `f7` 18 / 20 / 18, `f8` 1 / 1 / 1 (modes `f7` / `refine` / `refine4`), 0 with the safe cloud in every mode: the mode changes the accuracy of the range, not whether the box is found |
| This version against the development build it was tested as (desktop, every third set of the box recording, nine configurations: the default, columns 2 alone, `f8` with and without the safe cloud, both networks in the modes `f7` and `refine4`, `f7` in `refine`) | byte-identical (156 of 156 output files in each) |
| `network:=f7 columns:=1 safe_cloud:=false` (the earlier default) vs the package of 2026-12-18 (desktop, the first 57 sets of the box recording, the three depth modes) | byte-identical (228 of 228 output files in each mode) |
| The node with no launch argument (desktop) | starts with network `f8`, twice the column rate on 116° windows and the safe cloud; `network:=f7` and `depth_mode:=refine4` start at the standard column rate; `network:=f7 columns:=2` and `depth_mode:=refine4 columns:=2` are refused at start-up with a message that names the setting to change |
| `scripts/download_models.py` with no argument on the Orin NX (2026-12-21) | installs the five shipped engines after a load check (1.2 s), the default one first |
| GPU time per set on the Orin NX at 612 MHz with the installed engines (`depth_offline`, 8 synthetic sets, the last one 300 times, twice) | default (columns 2, `refine`) 66.8 ms; mode `f7` at columns 2 64.8 ms; columns 1, `refine` 38.4 ms; `f7`, columns 1, `refine` 38.4 ms |
| The Orin engine of the default configuration on the 8 synthetic sets with truth | pixels off by more than 10 %: 3.61 % (desktop FP16 engine of the same weights 3.26 %); inside 4 m right with trust 89.6 % (89.8 %) |
| The node with no launch argument on the Orin NX at 612 MHz, `fake_cameras` at 25 Hz (500 and 300 clouds) | 15.0 clouds per second, GPU 66.3 ms per set, 96 and 102 ms images → cloud (2 of 5 camera sets skipped); `columns:=1`: 25.0 per second, 38.0 ms, 53 ms; `network:=f7 columns:=1 safe_cloud:=false`: 25.0 per second, 38.0 ms, 49 ms; `depth_mode:=refine4`: 23.9 per second, 41.8 ms |

**Not tested yet:** the node with the real OAK cameras on a drone, the planner consuming the clouds on the drone, and a flight. The
per-pixel depth of this network on real flights was checked in the research project (flight videos, floor flatness 2.4–3.0 cm), but
not through this package. The safe cloud and the finer columns were tested on recordings and on the bench only: not in flight.

## Changes from the previous package

- Input: the four per-camera topics as before (`input_image_topics`). The concatenated image is not used.
- Calibration: the kalibr camera chain instead of rectification maps (`final_maps_*`), `cam0_to_centroid.yaml` and
  `depth_corrections.yaml`; those files and `scripts/depth_calibration.py` are gone. The per-pair baseline / offset corrections are
  not needed: the pairs are rectified from the chain itself.
- Output: `/depth/pointcloud/combined` as before (unorganised now: only valid points, no NaNs). The per-pair topics
  `/depth/pointcloud/pair_X_Y` became per-camera topics `/depth/pointcloud/cam_k`.
- Removed parameters: `onnx_model_path`, `execution_provider`, `model_type`, `stereo_pairs`, `calibration_base_path`,
  `calibration_resolution`, `transform_config_path`, `filter_disparity` (now `trust_min`), `run_parallel`,
  `num_pointcloud_workers`, `logging.*`.
- `scripts/download_models.py` no longer downloads: the network is in the repository and the script builds the engine.
- Since 2026-12-18: the depth mode (`depth_mode`: `f7`, `refine` = the previous behaviour and the default, `refine4`; see
  [Modes](#modes)). The launch files pass `models_dir` instead of `engine_path`, and `scripts/download_models.py` also installs the
  engine of `refine4` (`models/f7_b224_s2d_t6s.plan`).
- Since 2026-12-21: new defaults: network `f8`, twice the column rate (launch argument `columns`, default `auto`) and the safe cloud
  (`safe_cloud`, default `true`); see [Default configuration](#default-configuration). The default publishes about 15 clouds per
  second on an Orin NX at 612 MHz instead of 25; `columns:=1` gives 25. `scripts/download_models.py` installs five engines, the
  default one being `models/f8_b224_s2d_c20.plan`. The earlier behaviour is `network:=f7 columns:=1 safe_cloud:=false`.
- In `swarm-nxt`: the "Camera Calibration" step of `docs/drone-setup.md` changes (copy the camera chain instead of the maps); the
  playbook and the launch template work as they are. The `onnxruntime-gpu` installation is no longer needed for depth.

## Troubleshooting

- **"cannot open the TensorRT engine"**: run `python3 scripts/download_models.py` on the drone (the default configuration needs
  `models/f8_b224_s2d_c20.plan`, which a copy of the package from before 2026-12-21 did not install; `depth_mode:=refine4` needs
  `models/<network>_b224_s2d_t6s.plan`).
- **"TensorRT could not load ..."**: the engine was built on another board or TensorRT version; `python3 scripts/build_engine.py --force`.
- **"No complete image set"**: the four topics are not all publishing, or their stamps differ (`sync_policy: approx`), or the driver
  publishes only the assembled image (`publish_cams_individually: true`).
- **"image is W x H, the calibration says ..."**: the driver resolution and the calibration differ (the calibration must be for
  1280 × 800 images if the cameras run at that size).
- **Cameras reported far from 90° apart at start-up**: wrong calibration file or topic order.
- **Close points all around the drone**: the propeller guard is seen; use the body masks.
- **Low rate**: check `verbose: true`. At 612 MHz the GPU time is about 66 ms per set in the default configuration (about 15 clouds per
  second) and 36-38 ms with `columns:=1` (25 per second from 25 Hz cameras). Other GPU users (a second network) share the GPU.
  `refine4` needs about 43 ms at 612 MHz and publishes about 24 clouds per second from 25 Hz cameras.
