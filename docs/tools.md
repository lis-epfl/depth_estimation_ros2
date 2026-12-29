# Tools

| Tool | What it does |
|---|---|
| `scripts/download_models.py` | checks the network files, installs the engines of the Orin or builds them ([engines.md](engines.md)) |
| `scripts/build_engine.py` | builds one engine |
| `scripts/make_body_masks.py` | makes the body masks of a drone from a flight recording ([masks](calibration_and_masks.md#body-masks)) |
| `scripts/measure_body_turn.py` | measures how the drone's frame is turned against its cameras, and prints the line for its settings ([how](calibration_and_masks.md#measure-the-turn)) |
| `ros2 run depth_estimation_ros2 fake_cameras` | sends picture files as the four cameras |
| `ros2 run depth_estimation_ros2 depth_offline` | the node's whole path on picture files, without ROS |
| `scripts/obstacle_check.sh` | counts what the map builder would clear of a recorded obstacle |
| `scripts/export_refine.py`, `export_protect.py`, `export_side.py` | turn trained weights (PyTorch) into the files of the refinement stage. For development only |

## fake_cameras

```bash
ros2 run depth_estimation_ros2 fake_cameras c0.jpg c1.jpg c2.jpg c3.jpg --rate 30
```

Four files per set, in the order cam0 .. cam3. More sets (8, 12, ... files) are sent in turn. With one set all the time the calibration alarm can ring although the file is right: judge the calibration only with changing pictures. `--rate` is 30 when not given; `--raw bgr8` (or `rgb8`, `mono8`) sends raw pictures on the topics `.../image_raw` (give the node these names in `input_image_topics`, and `use_compressed_image: false`); `--prefix` changes the
topic names.

## depth_offline: the node without ROS

For a look at one situation, for comparisons and for times. With the package built and sourced, in the package's folder:

```bash
# sets.txt: one line per set = the four pictures and the beginning of the output names, separated by spaces
ros2 run depth_estimation_ros2 depth_offline --models models --network f9 --mode refine --cloud node \
    --calib config/calibration/kalibr_imucam_chain.yaml --mask-dir config/body_masks/nxt3 --list sets.txt
```

`--cloud node` gives **the cloud that the node publishes on the drone** with this network (`f8` when none is named). Without it the tool writes trusted readings only (from trust 0.9 on).
(Until 2026-12-25 this was not true for `f10`: the tool let 6 of the 24 neighbours confirm an uncertain near reading, the node 16, so its clouds held about 2 % more marking points than the node's. Now both take the same number, and `--safe-support` changes it.)
Leave out `--mask-dir` for a drone without a mask; add `--lens-terms <file>` if the drone uses lens terms (the node finds that file by itself, this tool only tells you when you forgot it).

It writes for every set `<name>_cloud.bin` (float32, x y z per point), `_q.bin` (18 / distance, four windows of 264 x 264 pixels), `_trust.bin` and `_state.bin` (0 nothing, 1 measured, 2 copied from a neighbour).

| Option | Meaning |
|---|---|
| `--images c0 c1 c2 c3 --out <name>` | one set instead of a list |
| `--mode f7\|refine\|refine4`, `--network f9\|f8\|f7`, `--columns 1\|2`, `--fast auto\|true\|false` | as the launch arguments. There is no other engine in reserve here: what cannot run is an error |
| `--iters 300` | repeats the last set, prints times and in how many repetitions the output differed (must be 0) |
| `--stage-timing` | time of every step |
| `--self-test` | the start check of `f9` (needs `--images` or `--list` as well) |
| `--second-look` | as the parameter `second_look` |
| `--view 4 --calib ... --mask-dir ...` | prints how much the body masks hide and the view that `camera_info_vfov_deg: 0.0` would report, and ends |
| `--map-poses <file>` | with `--cloud node` and `f10`: [the cloud for a map of small voxels](map_cloud.md), as the node sends it with these poses. One line per picture set: `x y z qx qy qz qw` of the drone in the map's frame, then `x y z` of every other drone that is to be taken out; `-` = no pose for this set (the cloud as without the option) |
| `--map-voxel 0.1`, `--map-min-points 2`, `--map-half-xy 5.3`, `--map-half-z 2.3`, `--zone-side 0.35`, `--zone-along 0.35`, `--zone-d2 0.05` | as the node's parameters `map_voxel_size` ... `drone_zone_d2` |

All options are described at the top of `src/tools/depth_offline.cpp`.

## obstacle_check.sh

```bash
scripts/obstacle_check.sh <recording> <folder with the clouds of depth_offline>
```

Works like the map builder (voxels of 0.2 m, one point stops a ray) and prints how many rays get through the obstacle and how many voxels behind it end up free. `PASS`: nothing behind the obstacle is
freed, and at most 1 % of the rays get through. A recording holds the pictures of the four cameras, the drone's pose for every set and the obstacle as a box in the room; the format is
written at the top of the script. It needs Python with numpy and scipy.
