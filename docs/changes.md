# What changed, and how to get the old behaviour back

## Updating

On every drone, after `git pull`:

```bash
cd ~/ros2_swarmnxt_ws/src/depth_estimation_ros2 && python3 scripts/download_models.py
cd ~/ros2_swarmnxt_ws && colcon build --symlink-install --packages-select depth_estimation_ros2
```

**As long as `f9` is only on the branch `f9` and not on `main`,** write `git fetch && git switch f9` instead of `git pull`. `drones_update.yml` of `swarm-nxt` puts the drone back to `main` (`version: "main"` in that file; with `"f9"`
there it brings this version to all drones). The node on `main` does not know `f9`: with `network: "f9"` in the settings file it stops at the start.

Then look at `config/calibration/drone_params.yaml` of the drone. Entries there win over the new defaults, and old ones stay in force. **Delete them, unless you want them:**

- `lens_terms_file` (it stood in the example of the previous version): the node finds the lens terms beside the calibration file by itself. An old path stops the node when that file is gone, or brings the old lens terms to a new calibration;
- `columns` and `depth_mode`: with a value other than the default `f9` cannot run;
- `body_mask_dir`, `safe_cloud`, `trust_min` and `refine_model`.

**An entry `network` decides which version runs**: `"f9"`, `"f8"` (the default until 2026-12-24), or no entry: `f10`, the default since then. Look at the line `Network: ...` in the log.

**If you made a body mask on this drone, copy it before the update.** The update replaces `config/body_masks/<drone>` by the mask of the package if that has one of the same name (nxt1, nxt3, nxt6, nxt10), without a word when `swarm-nxt`
does the update. In the new place it stays, and the launch file takes it first:

```bash
mkdir -p config/calibration/body_masks && cp -r config/body_masks/<drone> config/calibration/body_masks/
```

If the build ends with `undefined reference to ...`, delete `build/depth_estimation_ros2` in the workspace and build again.

**Does the map builder get the drone's pose from the onboard odometry?** Then write `wait_for_pose: true` into `config/calibration/drone_params.yaml` before you select `f9`: its clouds are there before the pose, and most of them would be thrown away
([why](map_builder.md#the-pose)). With motion capture nothing is lost.

## Several drones among obstacles: settings and a simulation (2026-12-29)

No code changed. New page [fleet_flight.md](fleet_flight.md): the settings for a flight of several drones in one place, and a study of five and six drones among four obstacles with the fleet's planner and map builder. What to know:

- **`drones_update.yml` of `swarm-nxt` installs `main`, which is `f8`**: write `version: "f10"` there as long as this version is only on the branch `f10`. And `enable_depth` is `false` by default.
- With `pose_at_imu: true` (the fleet's setting since 18 December 2026) the pose on `/tf` is in the frame of the calibration: **no `body_from_calib`**. The recordings on which this version was tested were flown like that.
- Simulated, five drones among two boxes and two plates: nobody touches anything (pairs 0.71 m and more, obstacles 0.42 m), but the roaming jams when goals fall close together, one silent planner stops all the others, and the planner leaves no margin beside obstacles. The cures are outside this package.

## The cloud for the map builder of December (2026-12-25)

The fleet's map builder has voxels of 0.1 m and takes two points for an obstacle since 11 December 2026. **With it the cloud of `f10` as it was on 24 December marks points in free air** (its stop points, and the halo of other drones). New, and on by itself with `f10`: the node sorts the cloud into the map's own voxels
and takes the other drones out along the line of sight: [map_cloud.md](map_cloud.md). `map_cloud: "false"` in the settings file brings the cloud of 24 December back, bit for bit.

- **Needs** the drone's pose on `/tf` (frame `world`, name `pointcloud_frame_id`), as the map builder does. Without it the node says `map_cloud: NO POSE ...` and sends the old cloud.
- New parameters: `map_cloud`, `map_frame`, `map_voxel_size`, `map_min_points`, `map_half_xy`, `map_half_z`, `map_pose_wait_ms`, `other_drones`, `gated_drones`, `tracked_topic`, `tracked_timeout_s`, `drone_zone_side`, `drone_zone_along`, `drone_zone_d2` ([parameters.md](parameters.md#the-cloud-for-a-map-of-small-voxels)).
  The node asks the map builder for its voxels and its drones; nothing has to be set for the fleet's.
- The package now needs `std_msgs` (part of every ROS 2 installation).
- `depth_offline`: `--map-poses` and its companions; and **`--cloud node` with `f10` now is the node's cloud** (it confirmed uncertain near readings with 6 neighbours instead of the node's 16 until now).
- `f8`, `f9` and `f7` are untouched: the same clouds as before. With the map builder of December `f8`'s and `f9`'s uncertain points mark as well, and they have no cure yet ([map_cloud.md](map_cloud.md#f8-and-f9)).

## Network f10 (2026-12-24)

New, and **the default**: it runs when no `network` is set. `network:=f8`, or `network: "f8"` in `config/calibration/drone_params.yaml`, brings back the version that has flown. It measures small things in the air at their right distance, gives up to 25 clouds per second and has a cloud rule of its own:
[f10.md](f10.md). **With `f8` and `f7` nothing changes, with `f9` next to nothing**: `f8` and `f7` give the same clouds bit for bit, `f9` the same up to the build of its engine, which is new for the new version of the kernels (half of its distances move by less than 0.35 %, 1 % of the pixels change between trusted and uncertain).

New with every network: `scripts/measure_body_turn.py` [measures how the drone's frame is turned against its cameras](calibration_and_masks.md#measure-the-turn). And the warning `NO CLOUD ...: image sets come in, but none gets through` no longer comes in the first second after the cameras' pictures arrive again; it could, for the 50 ms that the first cloud needs.

## Since the version of 2026-12-21

The version of 2026-12-21 was still the default then (since 2026-12-24 it is `f10`): network `f8` with its cloud rule and its pace. The new version is network **`f9`** and has to be selected: `network:=f9`, or `network: "f9"` in `config/calibration/drone_params.yaml`
([how](../README.md#which-version-f10-f9-f8-or-f7)). **Without that, the points of a cloud are the same as before, bit for bit** (compared on 120 picture sets of three flights, for `f8`, `f7`, `columns:=1`, `refine4` and `depth_mode:=f7`), with one exception:
the lens terms in the first row of the next table.

### New for all networks

| New | What it means for you | Back to the old behaviour |
|---|---|---|
| **Lens terms** are taken from the folder of the calibration file, wherever that is. Before, only those in `~/vio_calib/current` were found | the start line says `+ lens terms <file>`. A calibration in `config/calibration/` now uses the lens terms beside it: **distances change by 7 to 17 % if they were missing before**. They were wrong then | `lens_terms_file: "none"` |
| **A cloud without any point is not sent** | the map builder takes one for free space everywhere | - |
| **Damaged pictures** give no cloud. Before, an older picture of that camera was used without a word | an error line names the camera | - |
| Damaged engine and weight files and impossible calibrations are refused | the line names the file | - |
| **Calibration alarm** | `The calibration file fits the cameras` or `THE CALIBRATION FILE DOES NOT FIT THE CAMERAS ANY MORE`, also on `/diagnostics`. At the start `THE CALIBRATION FILE MAY BE WRONG` if the cameras stand closer or farther apart in the file than on the drone (`camera_distance`, by more than 10 %) | `calibration_alarm: false` |
| Message `NO CLOUD for 1.2 s: <reason>` | names the camera or the step that is stuck | - |
| Messages `NO MAP for 1.2 s ...` and `NO MAP BUILDER ...` | the clouds go out, but no maps come: the map builder has ended, it hangs, it does not run, or it has no pose. Nobody said so before | - |
| Warnings `HARDLY ANY DEPTH`, `THE NETWORK'S OUTPUT IS BROKEN`, `NOT FOR FLIGHTS`, and how much of the view the body masks hide | [messages.md](messages.md) | - |
| **Names that the node does not know** (`UNKNOWN PARAMETER`, `UNKNOWN ARGUMENT`) are reported; `ros2 param set` on the running node is refused | before, such a setting had no effect, without a word. An old settings file may now show such lines: delete those entries | - |
| **`wait_for_pose`** (off by default) | with `true` a finished cloud waits for the drone's pose, 0.2 s at most. Needed when the pose comes from the onboard odometry, above all with `f9`, whose clouds are there sooner ([more](map_builder.md#wait-for-the-pose)) | - |
| **For the map builder**: `docs/map_builder_faults.patch` (it can end in flight), two patches that make it faster and more careful, and `config/map_builder_fastdds.xml` | the depth node changes nothing of it: [what they do and how to put them in](map_builder.md#first-two-faults-of-its-own) | - |
| Body masks of nxt1, nxt3, nxt6 and nxt10 (`body_mask:=own`) | the default with `f8` and `f7` stays the common mask `fleet`; it hides 6 to 22 % of the floor within 4 m, and the log says so | - |
| `camera_info_vfov_deg: 0.0`: the reported view is worked out from the calibration and the masks | only for a drone with the mask `fleet` | default: the fixed view as before |

### Only with f9

Each of these can also be set by itself, with any network.

| New | What it means for you | Without it |
|---|---|---|
| **Fast engine** with weights trained further: 23.9 instead of 66.8 ms per set; more accurate, fewer readings behind a surface | the node must say `Fast engine: self-test passed`; run `download_models.py` after the update | `network:=f8` |
| **30 clouds per second** instead of 15 once the map builder has its [repair](map_builder.md#first-two-faults-of-its-own) and while it keeps up (`max_rate_auto`), otherwise 15 (`max_rate`) | obstacles are in the map sooner, and fewer are missing ([numbers](map_builder.md#it-must-be-faster-than-the-clouds)). The clouds are 33 instead of 100 ms old. At 30 per second more work for the computer: 16 instead of 12 W with the map builder | `max_rate_auto: false`: always 15 |
| **Cloud rule** (`own_reading_rule`): limits that depend on the surroundings, stop points, nothing vanishes nearer than 0.3 m | near surfaces stay in the map (1 instead of 5 % without anything that stops the rays). **`f9` needs it** | `own_reading_rule: false`. Not for flights |
| **Covered or black camera** is recognised (`covered_camera_voxel: 0.2`) | the log says `A PICTURE THAT SHOWS NOTHING`; the drone is no longer walled in by false points | `covered_camera_voxel: 0.0` |
| **Body mask**: the drone's own one or none (`body_mask:=auto` means `own`) | the floor is seen in full. The common mask for all drones left 6 to 22 % of the floor within 4 m without points | `body_mask:=fleet` |
| **Quicker node** (`fast_decode`, `large_messages`) | clouds about 9 ms younger and none late when other programs are busy; the same clouds | `fast_decode: false`, `large_messages:=false` (both or none) |
| `second_look`: one more picture pair per set, for places with wires ([more](how_it_works.md#the-second-look)) | only when you switch it on. It needs the fast engine | default: off |

## What the version of 2026-12-21 changed

Network `f8` (trained with real pictures too), twice the column rate and the safe cloud became the defaults; 15 instead of 25 clouds per second. The behaviour before that:
`network:=f7 columns:=1 safe_cloud:=false`.

## Coming from the old S2M2 / ONNX package

- **Calibration:** the camera chain of the visual odometry (`kalibr_imucam_chain.yaml`, with its [lens terms](calibration_and_masks.md#lens-terms)) instead of rectification maps (`final_maps_*`), `cam0_to_centroid.yaml` and `depth_corrections.yaml`.
- **Topics:** `/depth/pointcloud/combined` as before, but only valid points. `/depth/pointcloud/pair_X_Y` became `/depth/pointcloud/cam_0` .. `cam_3`.
- **Removed parameters:** `onnx_model_path`, `execution_provider`, `model_type`, `stereo_pairs`, `calibration_base_path`, `calibration_resolution`, `transform_config_path`, `filter_disparity` (now `trust_min`),
  `run_parallel`, `num_pointcloud_workers`, `logging.*`.
- **ONNX Runtime** is no longer needed. `scripts/download_models.py` installs the engines that are in the repository.
- **`swarm-nxt`:** the playbook and the launch template work as they are; in the drone setup copy the camera chain instead of the maps.
