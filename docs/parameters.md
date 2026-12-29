# Parameters, launch arguments, topics

Defaults in this page are those of the code. Where a parameter file of the package sets something else, the page says so. The two parameter files are
`config/depth_omninxt_params.yaml` (the drone) and `config/depth_params.yaml` (development: frame `world`, `trust_min` 0.9, debug picture on).

**Which value wins:** an entry in `config/calibration/drone_params.yaml` wins over the launch argument, the launch argument over the parameter file of the package, and that
over the default in the code. Launch arguments are given with `:=`, entries in a file with a colon (`own_reading_rule: false`).

**Defaults with "`f9`:"** hold with network `f9` only. With `f8` and `f7` these settings are off, as in the version of 2026-12-21 ([which version](../README.md#which-version-f10-f9-f8-or-f7)). Each of them can also be set by hand, with any network.

**Decimal points:** where the default below has one, the value needs one. `columns: 2` or `range_max: 20` stops the node at the start.

**All parameters are read once, at the start.** `ros2 param set` on the running node is refused. Change the file or the launch command and start the node again.

**Typing errors:** a name that the node or the launch file does not know has no effect. The log says `UNKNOWN PARAMETER` or `UNKNOWN ARGUMENT` (the second one only when you start the launch file of this package yourself).

## Launch arguments

`depth_estimation_omninxt.launch.py` (the drone) and `depth_estimation.launch.py` (development; without `pointcloud_frame_id`).

| Argument | Default | Meaning |
|---|---|---|
| `pointcloud_frame_id` | `drone_centroid` | name of the frame of the points. Give the drone's name in the transform tree: with a name that the tree does not know, the map builder throws every cloud away |
| `calibration_file` | empty | camera chain of this drone; empty: `config/calibration/kalibr_imucam_chain.yaml`, else `~/vio_calib/current/kalibr_imucam_chain.yaml` with its lens terms |
| `body_mask` | `auto` | `own` (the drone's own mask, else none), `none`, the name of a folder in `config/body_masks`, or a path ([masks](calibration_and_masks.md#body-masks)). `auto` = `own` with `f9`, `fleet` with `f8` and `f7` |
| `depth_mode` | `refine` | `f7`, `refine` or `refine4` ([modes](how_it_works.md#depth-modes)) |
| `network` | `f10` | **which version runs**: `f10` (the default since 2026-12-24, [its page](f10.md)), `f9`, `f8` (the version that has flown, the default before) or `f7` (the first, synthetic pictures only). The launch files take the mask, `large_messages` and `max_rate` from it, also when it stands in the drone's settings file |
| `columns` | `auto` | `auto`, `1` or `2`: how finely the network looks along the picture rows. `auto` = 2 with `f9` and `f8` in the modes `f7` and `refine`, else 1. `f9` exists for 2 only |
| `safe_cloud` | `true` | safe points where the node is unsure ([cloud rule](how_it_works.md#the-cloud-rule)) |
| `fast_engine` | `auto` | for `f9`, which runs on the [fast engine](engines.md). `auto`: if it cannot run here, `f8` takes over, with an error line; `true`: the node stops then; `false`: it is not even tried, and `f8` runs with the other settings of `f9` |
| `max_rate` | `auto` = `f9`: 15; `f8` and `f7`: 0, because they are slower than the cameras anyway | clouds per second at most; `0` = one for every set. Whole sets are left out before anything is computed, so with cameras at 30 per second the possible rates are 30, 15, 10, 7.5 ...: `25` also gives 15. With cameras at 25 per second 15 gives 12.5. **Do not raise it**: `max_rate_auto` (below) goes to every set by itself while a cured map builder keeps up ([why](map_builder.md#it-must-be-faster-than-the-clouds)) |
| `large_messages` | `auto` = `f9`: `true`; else `false` | 16 MB of shared memory for the clouds instead of 512 KB ([why](performance.md#shared-memory)). Has no effect with `ROS_LOCALHOST_ONLY=1`; a profile that is already named in `FASTRTPS_DEFAULT_PROFILES_FILE` is kept |
| `write_row_map` | `false` | `true` for ONE flight right after a new calibration: writes the map of the [calibration alarm](calibration_and_masks.md#the-calibration-alarm) beside the calibration file |
| `params_file` | the file of the package | another parameter file |
| `drone_params_file` | `config/calibration/drone_params.yaml` if it exists | settings of this drone; a file named here has to exist |

## Input

| Parameter | Default | Meaning |
|---|---|---|
| `input_image_topics` | `/oak_ffc_4p_driver_node/CAM_A..D/compressed` | four topics, in the order cam0 .. cam3 of the calibration |
| `use_compressed_image` | `true` | `false`: raw pictures (`bgr8`, `rgb8`, `mono8`) |
| `sync_policy` | `exact` | `exact`: the four pictures of a set have the same stamp; `approx`: within `sync_slop_seconds` |
| `sync_slop_seconds` | `0.005` | seconds, for `approx` |
| `max_rate` | `f9`: `15.0`; else `0.0` | see the launch argument |
| `max_rate_auto` | `true` | every set gives a cloud as long as the map builder is cured and keeps up. (With `f10` every set that the network can begin with in time: [25 of 30](f10.md#the-default-and-how-to-go-back).) **Cured:** it has the parameter `border_fault_cured`, which [map_builder_faults.patch](map_builder.md#first-two-faults-of-its-own) gives it; the node asks for it. **Keeps up:** the node hears that from the maps of the node that reads its clouds. **To begin:** for 2 s every cloud has got one map, within 0.85 of the time between two sets (28 ms at 30 per second, 34 ms at 25; the way of the cloud counts, about 3 ms, and 10 to 20 ms more with `large_messages:=false`), and no map comes while one cloud is left out as a test. **Back to `max_rate`:** after three maps in a row that took longer than 0.95 of that time (32 ms), when three clouds have no map, when the network itself needs longer than that, and always without a map builder. A try that lasts less than 10 s doubles the wait before the next one, up to one minute. `false`: `max_rate`, whatever the map builder does. [Tests on the Orin and what it costs](map_builder.md#it-must-be-faster-than-the-clouds) |
| `fast_decode` | `f9`: `true`; else `false` | pictures are decoded as they arrive, by the package's own JPEG decoder and only where the network looks. Same clouds, about 6 ms sooner |
| `gpu_preprocessing` | `true` | pictures are prepared on the GPU. `false`: on the CPU, about 25 ms of four cores; `f9` cannot run then, and the covered-camera check is off |

## Calibration of the drone

| Parameter | Default | Meaning |
|---|---|---|
| `calibration_file` | set by the launch file | camera chain (kalibr / OpenVINS) |
| `lens_terms_file` | empty: `flight_stiffness.env` or `lens_terms.env` beside the calibration file, if there is one | the lens terms that belong to the calibration. A path: that file; `"none"`: without, distances of the fleet's drones are then 7 to 17 % off ([more](calibration_and_masks.md#lens-terms)) |
| `lens_theta_max` | `[0.0, 0.0, 0.0, 0.0]` | radius of each lens's picture circle, in focal lengths; 0 = use the next line |
| `lens_fov_limit_deg` | `103.0` | degrees from the lens axis up to which a picture is used |
| `camera_distance` | `0.0`; **`0.15` in both parameter files** | metres between neighbouring cameras on the drone, lens to lens. The node warns at the start if a distance in the calibration file differs by more than 10 %. `0.0` = it only compares the four distances with each other. Another airframe: measure it and set it |
| `body_from_calib` | empty (= no change) | 4 x 4 transform, row by row, from the calibration's frame to the frame of the points ([how to measure it](calibration_and_masks.md#measure-the-turn)) |
| `body_mask_dir` | set by the launch file | folder with `cam0.png` .. `cam3.png`; empty = no mask |

## The cloud

| Parameter | Default | Meaning |
|---|---|---|
| `trust_min` | `0.9`; **`0.7` in `depth_omninxt_params.yaml`** | trust (0 to 1) from which a reading is a surface. Keep 0.7 on the drone: the cloud rule was tuned with it |
| `range_min`, `range_max` | `0.3`, `40.0` | metres from the camera. A trusted reading nearer than `range_min` gives a point at `range_min`: it does not hide parts of the drone (a [mask](calibration_and_masks.md#body-masks) does). Never go above 0.5: a wall at 1.0 m gets all its points at 1.5 m with `range_min: 1.5`, and the map loses the wall. What is farther than `range_max` gives no point, and the map takes the whole direction for free: never go below 10 |
| `point_stride` | `1` | every n-th pixel in both directions. Leave it at 1: the map builder needs ten points in a voxel |
| `keep_filled_pixels` | `false` | also use pixels that were only copied from a neighbour (they have no trust value) |
| `pointcloud_frame_id` | `drone_centroid` | see the launch argument |
| `wait_for_pose` | `false` | `true`: a finished cloud waits until a pose of the frame `pointcloud_frame_id` with its stamp or a later one has come on `/tf`, 0.2 s at most. **Set it when the pose comes from the onboard odometry** ([why](map_builder.md#wait-for-the-pose)). While no pose comes at all, nothing waits. Only the cloud of all cameras waits (`combined_pointcloud_topic`) |
| `publish_combined_pointcloud` | `true` | the cloud of all cameras |
| `combined_pointcloud_topic` | `/depth/pointcloud/combined` | its topic |
| `publish_camera_pointclouds` | `false` | one cloud per camera as well (with [`map_cloud`](#the-cloud-for-a-map-of-small-voxels): the readings only, without the points that end rays) |
| `camera_pointcloud_topic_prefix` | `/depth/pointcloud/cam_` | their topics: this and 0 .. 3 |

`trust_min` 0.7 was chosen with a replay of a flight of three drones through the fleet's map builder: with 0.9 the map shows a fifth less structure; with 0.5 it holds three times as many voxels that a stricter setting
never confirms.

## The cloud rule

The defaults belong together: they were chosen as one set, for `f9`. With `f8` and `f7` only the first two rows have an effect. With values that open the map the node writes `NOT FOR FLIGHTS`. What each does: [how_it_works.md](how_it_works.md#the-cloud-rule).

| Parameter | Default | Meaning |
|---|---|---|
| `safe_cloud` | `true` | `false`: only trusted readings give points, and `own_reading_rule` has no effect. **Not in flight** |
| `safe_fill_radius` | `8` | pixels (2.2 per degree) within which a trusted surface is looked for; 1 to 40; larger closes wider gaps and makes objects thicker |
| `own_reading_rule` | `f9`: `true`; else `false` | `false`: one trust limit for every pixel. **Not in flight with `f9`**. No effect with `f10`, which has [a rule of its own](f10.md#what-is-different-inside) |
| `safe_near_range` | `4.0` | metres; an uncertain reading nearer than this still gives a point where nothing else does. `0.0` = off, not in flight |
| `safe_near_trust`, `safe_near_trust_filled` | `0.10`, `0.10` | from this trust on: where no safe value exists / in front of a safe value that lies farther away |
| `safe_sparse_cell` | `0.1`; `f10`: `0.14` | metres; uncertain points are thinned to one per cell of this size (smallest value 0.05). `0.0` = not thinned. Not more than 0.2, the voxel of the map |
| `safe_share` | `0.1` | `f10` only: 0.05, 0.1 or 0.25. The probability that something stands nearer than the point up to which the map's ray may go. 0.25 leaves more free space near blank walls and misses more thin things ([numbers](f10.md#settings)) |
| `safe_sparse_trust` | `0.4` | uncertain near readings below this trust are thinned |
| `safe_stop_factor` | `0.8` | an uncertain near point stands at this share of the distance read (0.3 to 1.0) |
| `safe_front_stops`, `safe_front_gap` | `true`, `0.1` | a stop point where the surface may come at least this much nearer (metres) than the safe point |
| `safe_guard_gap` | `0.1` | metres; the same in front of a reading below `trust_min` that was accepted because its neighbours agree. With it hardly a direction ends farther away than with `own_reading_rule: false` ([numbers](how_it_works.md#the-cloud-rule)). A large number switches it off |
| `safe_sparse_edge` | `true` | thin the safe values that replace a trusted reading beside a nearer edge |
| `safe_sparse_weak`, `safe_sparse_fill` | `false`, `false` | thin the safe values that rest on little / all safe values |
| `covered_camera_voxel` | `f9`: `0.2`; else `0.0` | voxel size of the map builder in metres; used while a camera shows nothing ([covered camera](how_it_works.md#a-covered-or-black-camera)). `0.0` = off, else 0.05 to 1.0 |

## The cloud for a map of small voxels

With `f10` the node sorts the cloud into the voxels of the map builder: what, why and the tests are in [map_cloud.md](map_cloud.md). All of these are parameters of the settings file, none is a launch argument.

| Parameter | Default | Meaning |
|---|---|---|
| `map_cloud` | `"auto"` | `"auto"`: on with `f10`. `"true"`: also with `f9` (never run). `"false"`: the cloud as it was until 2026-12-24. Write the quotation marks: the value is a word |
| `map_frame` | `"world"` | the map's frame, the parent of the drone's pose on `/tf`; the map builder's `world_frame` is taken when it says one |
| `map_voxel_size`, `map_min_points` | `0.1`, `2` | the map builder's `voxel_size` and `min_points_per_voxel`. The node asks it, and what it answers counts; set them only for a map builder that does not answer |
| `map_half_xy`, `map_half_z` | `5.3`, `2.3` | metres around the drone that are sorted (1 to 12, 0.5 to 6) |
| `map_pose_wait_ms` | `15.0` | so long a finished cloud waits for the pose of its stamp (0 to 100) |
| `other_drones` | `["auto"]` | the frames of the other drones. `"auto"`: the map builder's `swarm_frames`, and no drone before it has answered or when it has no such list. `["names"]`: every frame on `/tf` named like `pointcloud_frame_id` with another number, whatever the map builder does (for tests without one). `["none"]`: no drone is taken out by the node |
| `gated_drones` | `["auto"]` | drones that are taken out only while relative localisation tracks them. `"auto"`: the map builder's `gated_frames`; `["none"]`: none |
| `tracked_topic` | `"auto"` | the topic that lists the tracked drones (`std_msgs/String`, names separated by blanks). `"auto"`: the map builder's `tracked_topic` |
| `tracked_timeout_s` | `0.5` | a list older than this counts for nothing; the map builder's value is taken when it says one |
| `drone_zone_side`, `drone_zone_along`, `drone_zone_d2` | `0.35`, `0.35`, `0.05` | the zone around another drone in which readings only end rays: metres beside the line of sight, metres before and behind the drone, and metres more per square metre of its distance |

## Network and engine

| Parameter | Default | Meaning |
|---|---|---|
| `depth_mode` | `refine` | see the launch argument |
| `network` | `f8` | see the launch argument |
| `columns` | `0.0` (= `auto`) | `1.0` or `2.0`. (1.5 is accepted, but no weights for it are in the package) |
| `columns_grid_w` | `0` | width of the pair windows in grid columns; 0 = 512, the only one with an engine |
| `fast_engine` | `auto` | see the launch argument |
| `second_look` | `false` | only with `f9`: one more picture pair per set with twice the rows, where the set before showed thin things near the drone: fewer gaps at thin wires in tests with drawn wires, for about 7 ms more per set. Never tried with a real wire. Needs its own engine ([more](how_it_works.md#the-second-look)) |
| `models_dir` | set by the launch file | folder of the network files and engines |
| `engine_path` | empty | a certain engine file instead of the one that fits the settings. `network` is then ignored; a name that ends in `_ops.plan` is taken for `f9`, any other for an older network. Give `columns` as well: without it the node takes 2 for `f9` and 1 for any other |
| `refine_model` | empty (= `auto`) | weights of the refinement stage in mode `refine`: `f7_refine_r37c2b.frf` with `f9`, `f7_refine_r26_fast.frf` with `f8` and `f7` ([other files](refinement.md)) |
| `refine_model2` | empty | weights of a second pass of the stage; not with `f9` |
| `protect_model` | empty | learned mask for thin objects ([refinement.md](refinement.md#protection-mask)); not with `f9` |
| `protect_threshold` | `0.0` | its threshold; 0 = the one in the file (0.10) |
| `disp_offset` | `0.0` | constant correction of the engine's shift, in grid pixels; `f9` cannot run with any other value. Leave it at 0 ([why](refinement.md#engine-offset)) |

## The reported view

What the service `get_camera_info` answers. The map builder clears only inside it ([map_builder.md](map_builder.md#the-reported-view)).

| Parameter | Default | Meaning |
|---|---|---|
| `camera_info_hfov_deg` | `110.0` | width of each cone in degrees |
| `camera_info_vfov_deg` | `100.0` | height in degrees. `0.0` = worked out from the calibration and the masks (only for the mask `fleet`; needs body masks) |
| `camera_info_tilt_deg` | `8.0` | degrees above the horizon |
| `camera_info_cones` | `4` | with `camera_info_vfov_deg: 0.0`: 4 cones (one per pair of cameras) or 8 (two per camera) |

## The calibration alarm

[What it does](calibration_and_masks.md#the-calibration-alarm). It only warns; no point of the cloud changes.

| Parameter | Default | Meaning |
|---|---|---|
| `calibration_alarm` | `true` | needs `gpu_preprocessing` |
| `calibration_alarm_period` | `1.0` | seconds between two looks. It warns when 8 looks in a row agree |
| `calibration_alarm_limit_deg` | `0.0` | degrees between the rows from which it warns; 0 = the tested limit (0.075). The limit for the distances goes with it |
| `calibration_alarm_map` | empty | a map of what this calibration leaves over although it is right; empty: the file beside the calibration file, if there is one |
| `calibration_alarm_write_map` | `false` | makes this map on one flight right after a new calibration (launch argument `write_row_map`) |

## Diagnostics

| Parameter | Default | Meaning |
|---|---|---|
| `verbose` | `false`; **`true` in both parameter files** | a line with rate, times and number of points every 5 seconds |
| `debug_grid` | `false`; `true` in `depth_params.yaml` | a picture of the four depth windows: above all readings, below those in the cloud |
| `debug_grid_every` | `3` | every n-th set |

## Topics and service

| Direction | Name | Type | |
|---|---|---|---|
| in | `/oak_ffc_4p_driver_node/CAM_A..D/compressed` | `sensor_msgs/CompressedImage` | the node always takes the newest complete set; it never works through a queue |
| in | `/tf` | `tf2_msgs/TFMessage` | the drone's poses, only with `wait_for_pose: true` |
| out | `/depth/pointcloud/combined` | `sensor_msgs/PointCloud2` | x y z as float32 in metres, only valid points, stamp of the pictures; about 3 MB |
| out | `/depth/pointcloud/safe_points` | `sensor_msgs/PointCloud2` | only the safe points, which the combined cloud holds too. Built only when somebody listens |
| out | `/depth/pointcloud/cam_0` .. `cam_3` | `sensor_msgs/PointCloud2` | with `publish_camera_pointclouds: true`, only when somebody listens |
| out | `/depth/debug_grid/compressed` | `sensor_msgs/CompressedImage` | with `debug_grid: true`, only when somebody listens |
| out | `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | the calibration alarm: fits / does not fit / not judged, once per second; whether the map builder sends maps, whether it is cured, and what `max_rate_auto` thinks of it; with `wait_for_pose: true` whether the poses come |
| service | `/depth_estimation_node/get_camera_info` | `depth_estimation_ros2/srv/GetCameraInfo` | for every cone: place, direction (z forward, x right, y down), width and height |

There is no topic that says "I am blind on this side" or "I have stopped": the node writes it into its log, and so to `/rosout` ([messages.md](messages.md)).
