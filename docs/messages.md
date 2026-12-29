# Messages of the node

In the order of a normal start, then what can go wrong. `cam0` .. `cam3` are the cameras in the order of the calibration (CAM_A .. CAM_D). Lines that come with network `f9` only ([which version](../README.md#which-version-f10-f9-f8-or-f7)) are marked **[f9]**.

## A normal start

| Line begins with | What to look for |
|---|---|
| `Settings of this drone: <file>` (from the launch file) | only when the drone has a settings file. `THE SETTINGS FILE ... HAS NO EFFECT`: its first line is not `depth_estimation_node:` |
| `Calibration: <file> + lens terms <file>` | are these the files of this drone? `..., without lens terms` is right only if the calibration was made without them |
| `Body masks: none, the whole view is measured` or `Body masks: <folder>/cam{0..3}.png (made on this drone): they hide 0.1 % of the view` | the drone's own mask or none; less than 1 % hidden. With `f8` and `f7` the default is the common mask, and the line is a warning ([below](#clouds-come-but-look-out)) |
| `cam0 <- <topic>: 1280x800, looks at azimuth ...` (four lines) | neighbours about 90 degrees apart; size as the cameras send it |
| `Columns: the network runs at 2.0 x the column rate`, `Depth mode: refine` | the default settings |
| `Network: f8 (trained with synthetic and real pictures, for finer columns), with the cloud rule and the pace of the version of 2026-12-21 ...` or `Network: f9 (the version of 2026-12-23 ...)` or `Network: f10 (the version of 2026-12-24 ...)` | **the version that runs.** Is it the one you want? If not: `network:=...`, or the entry `network` in the settings file of the drone |
| `Fast engine: self-test passed (...)` **[f9]** | **must be there with `f9`** |
| `JPEG images: the package's own decoder, only the ... % of the pixels that the network reads` **[f9]** | normal |
| `max_rate 0: a cloud for every image set that the network can work on, the newest one first` | normal with `f8` and `f7` |
| `max_rate 15: at most so many clouds per second, evenly spaced, until the map builder has said that its fault is cured and shown that it keeps up ...` **[f9]** | normal. The second number is what this computer can do |
| `max_rate 30: more than 15 clouds per second WHATEVER THE MAP BUILDER DOES ...` (with `f9` also for `max_rate 0`) | **set `max_rate` back to 15.** When the map builder falls behind, the map is 0.3 to 0.4 s old and up to 38 % of the clouds are lost ([numbers](map_builder.md#it-must-be-faster-than-the-clouds)) |
| `Map builder /map_builder_node_0: IT CAN END IN FLIGHT, and the planner would fly on with the last map ...` | the map builder does not say that its fault is cured (the line comes once; `/diagnostics` goes on saying it). The node stays at 15 clouds per second. Put `map_builder_faults.patch` into it ([how](map_builder.md#first-two-faults-of-its-own)) |
| `Map builder /map_builder_node_0: it keeps up, 25 ms per cloud (at most 32): EVERY IMAGE SET GIVES A CLOUD, 30.0 per second` | **the good line**, 2 to 4 s after the first maps |
| `Map builder /map_builder_node_0: it keeps up, 21 ms per cloud (at most 36): AS MANY IMAGE SETS GIVE A CLOUD AS THE NETWORK CAN DO (34 ms per set, the cameras send one every 33 ms)` | **the good line with `f10`**: 25 of 30 sets per second ([why](f10.md#the-default-and-how-to-go-back)) |
| `Map builder /map_builder_node_0: 43 ms per cloud; for a cloud from every image set it has to stay at 28 or less for some seconds. At most 15 clouds per second (max_rate)` | the map builder needs too long for every set: normal in a small room that it does not know yet and beside other busy programs. If it stays so: are there drones in the list `swarm_frames` that send no pose? `... not every cloud gets one map before the next cloud goes out`: normal in the first 3 seconds. Later, and with `it is gone` or `a second one reads the clouds`: `max_rate` holds; look at the map builder. `... the network needs 40 ms per image set here ...`: the GPU is too slow for every set (`f8` instead of `f9`, another program on it, a hot board) |
| `The maps of /map_builder_node_0 cannot be read here: ...` | the package `env_builder_msgs` is not known to this node: it stays at `max_rate`, and nobody notices when the maps stay away. Load the workspace of the planner before the start |
| `Subscribed to 4 compressed image topics` | normal |
| `map_cloud: with the pose of 'nxt3' in 'world' (/tf) the cloud is sorted into the map's voxels of 0.10 m: ...` **[f10]**, a few seconds later `map_cloud: the map builder /map_builder_node_0 has voxels of 0.10 m, 2 points for an obstacle, frame 'world': as set here`, `... cuts out the drones 'nxt1', 'nxt6' (its swarm_frames): these are the other drones here as well`, and with relative localisation `... only while relative localisation tracks them (its gated_frames, announced on '...'): so does this node` | the voxel size and the number of points must be the map builder's, the drones those that fly ([map_cloud.md](map_cloud.md)). With `verbose: true` every 5 s: `map_cloud: 125 of 125 clouds sorted into the map's voxels (...); other drones taken out: 3.0 a cloud, ...`: all clouds sorted |
| `wait_for_pose: a finished cloud goes out when a pose of 'nxt3' with its stamp or a later one has come on /tf ...`, then `wait_for_pose: the poses of 'nxt3' come; the last cloud has waited 35 ms for its own` | only with `wait_for_pose: true`. **The second line must come**, soon after the first clouds; the name must be the drone's. More than 10 ms all the time with a motion capture: its clock and that of the cameras differ ([why this matters](map_builder.md#wait-for-the-pose)) |
| `Ready: points in frame 'nxt3' on /depth/pointcloud/combined (trust >= 0.70, ...)` | the frame must be the drone's name, the trust 0.70 |
| `Safe cloud: ...` (with `f9` two lines) | **must be there**; the second line of `f9` is the cloud rule |
| `Reported view (get_camera_info) ...` | only when the map builder has asked and the view is worked out |
| `Calibration alarm: The calibration file fits the cameras` | **must come, complete, 12 to 20 seconds after the first pictures**; without it the calibration has not been checked ([alarm](calibration_and_masks.md#the-calibration-alarm)). `... as far as their rows tell it (...)`: a camera turned sideways could not be checked yet; wait for the complete line |

Every 5 seconds, with `verbose: true`:

```
15.0 Hz out (30.0 Hz in, 0 dropped, 0 bad, 75 left out by max_rate); per set: decode ... ms after the 4th image, GPU ... ms, cloud + publish ... ms; from the arrival of the 4th image to the published cloud ... ms (max ...);
from the image stamp ... ms (max ...); ... points
```

*Out* below `max_rate`: the GPU is too slow (`f8` instead of `f9`? another program on the GPU? GPU clock below 612 MHz?). *Dropped*: sets that were skipped because a newer one was there; the node always takes the newest.
*Bad*: sets with a damaged picture. *Left out by max_rate* is no fault.
With `wait_for_pose: true` the two times to the published cloud hold the waiting too, and the line ends with `with the waiting for the pose`.

## Errors at the start: the node ends

| Message | What to do |
|---|---|
| `cannot open calibration file ...` | copy the calibration ([README](../README.md#install), step 3) |
| `cannot open lens terms file ...` | an old line `lens_terms_file` in `config/calibration/drone_params.yaml` points to a file that is gone: delete the line, the node finds the lens terms beside the calibration file by itself |
| `cam1: intrinsics ... must be finite`, `need 4 intrinsics`, `distortion_model must be equidistant`, `missing cam3`, `cam0 and cam1 stand 149.624 m apart ...` | the calibration file is damaged or of another kind (or the positions of the cameras are missing or not in metres) |
| `Invalid topic name: ...` | a camera topic holds a forbidden sign, for example a space: correct `input_image_topics` |
| `cannot open the TensorRT engine ...`, `TensorRT could not load ...` | `python3 scripts/download_models.py` ([engines.md](engines.md)) |
| `... is damaged or not the file its .json describes` | restore the file from the repository, or an engine with `python3 scripts/download_models.py` |
| `body_mask: ... does not hold cam0.png .. cam3.png` | wrong name or incomplete folder |
| `body mask .../cam2.png is 640 x 400 pixels, the pictures of the camera are 1280 x 800` | the mask was made for pictures of another size: start with `body_mask:=none` (in the settings file: `body_mask_dir: ""`). A new mask is hardly ever needed |
| `network must be f9, f8 or f7, not '...'` | a typing error in `network` |
| `fast_engine is true, but only network f9 runs on the fast engine` | take `fast_engine` out, or select `network:=f9` |
| `finer columns need network f9 or f8`, `depth_mode refine4 does not run with finer columns` ... | the settings exclude each other; the line names the one to change |
| `trust_min must lie between 0 and 1`, `max_rate must be 0 (a cloud for every image set) or at least 2 clouds per second`, `covered_camera_voxel must be 0 (off) or 0.05 to 1 m` ... | a value that makes no sense; the line says what is allowed |
| `parameter 'columns' has invalid type` | a whole number where a decimal number belongs: write `2.0` |
| `refinement weights ...`, `protection detector ...` | a weights file that does not fit this version or these settings |

## No clouds

| Message | Cause | What to do |
|---|---|---|
| `NO CLOUD yet: <reason>` (from 5 s after the start on), `NO CLOUD for 1.2 s: <reason>` (from one second on, every 2 s) | the reason says where it hangs, see below | hold or land, then follow the reason |
| `CLOUDS AGAIN after 3.0 s without one` | it was one of the reasons, and it has ended | find the cause before the next flight |
| `cam2 (<topic>): cannot decode the compressed image`, `the compressed image is cut off (it has no end marker)`, `the raw image has fewer bytes than its header says, or a wrong step` | a damaged picture; this set gives no cloud. Damage in the middle of a picture that still has its end cannot be noticed | check the camera's cable and the USB connection |
| `cam2 (<topic>): image is W x H, the calibration says ...` | cameras and calibration have different sizes | run the cameras at the size of the calibration |
| `THE NETWORK'S OUTPUT IS BROKEN: no numbers at ... % of the pixels` | the engine returned something that is no number | land; restart the node. If it comes again: `network:=f8` (with `f8`: build its engine again) |
| `camera images: ...`, `pipeline: ...`, `result: ...`, `publish: ...` | an error in one step; the set gives no cloud | read the text; restart the node; report it |

The reasons behind `NO CLOUD`:

| Reason | What to do |
|---|---|
| `no images from any camera: does the driver run, are the topic names right ...` | start the camera driver; compare the names (`ros2 topic list`). It must run with `publish_cams_individually: true` |
| `no images from cam2 (<topic>), the other cameras deliver` | cable or defect of this camera |
| `all cameras deliver, but no four images belong together: their stamps are not identical ...` | the cameras are not synchronised; `sync_policy: approx` allows 5 ms between them |
| `the GPU has been working on one image set for 3.0 s ...` | restart the node; if it comes again, the computer |
| `a cloud has been waiting to be sent for 3.0 s: does a reader of the topic hang?` | stop the readers of the cloud one by one |
| `image sets come in, but none gets through: too little processor or GPU time?` | another program takes the processor or the GPU |
| `not one pixel of the four cameras gives a point: too dark, too bright, covered, or nothing nearer than range_max` | light, lenses, exposure. A cloud without points is never sent, because it would erase the map |
| one of the errors above | see there |

While no cloud comes, the map builder keeps its old map and the planner uses it ([map_builder.md](map_builder.md#no-clouds-old-map)).

## Clouds come, but look out

| Message | Cause | What to do |
|---|---|---|
| `NO MAP for 1.2 s from /map_builder_node_0 although the clouds go out: ...` (from one second on, every 2 s; after 20 s only every 30 s, until `MAPS AGAIN` comes) | the map builder has ended, it hangs, or it has no pose of the drone and throws the clouds away. **The planner flies on with the last map** | hold or land. **Never start the map builder again in flight** ([why](map_builder.md#the-drones-own-place)) |
| `NO MAP yet from /map_builder_node_0, which has been reading the clouds for 5 s: ...` | it has no pose with the name of the drone (`pointcloud_frame_id`) | do not take off. Look at the pose ([map_builder.md](map_builder.md#the-pose)), else start the map builder again on the ground |
| `NO MAP BUILDER: clouds have been going out for 10 s, and no program reads them and publishes maps ...` (every minute) | the map builder does not run, it has ended before its first map, it reads another topic, or it waits for ever for an answer of this node ([why](map_builder.md#first-two-faults-of-its-own)) | do not take off. Start it (again) on the ground. Without the fleet's map builder on purpose: normal |
| `The maps on /agent_0/voxel_grid have ended. From now on those of another map builder are heard, on ...` | two map builders were reading the clouds, and the first one has ended | does the planner read the maps of the other one? If not: hold or land |
| `MAPS AGAIN on /agent_0/voxel_grid after 3.5 s without one` | it was one of these reasons, and it has ended | find the cause before the next flight |
| `NETWORK f9 CANNOT RUN: ...`, then every minute `Network f8 runs because f9 cannot: ...` | see [engines.md](engines.md#if-f9-cannot-run) | do not take off before it is repaired, or go back to `network:=f8` |
| `A PICTURE THAT SHOWS NOTHING (cam1): a covered lens or no light. The drone is BLIND on that side` **[f9]** | [covered camera](how_it_works.md#a-covered-or-black-camera) | land. In the first 2 seconds after the start of the cameras: normal |
| `A CAMERA PAIR MEASURES NEXT TO NOTHING (trusted share of its pixels: cam0 + cam1 3.1 %)` **[f9]** | a fogged, dirty or covered lens, too little light, or nothing but blank walls. **The two pairs of one camera: it may have been turned by a hit. Three or four pairs: the calibration file belongs to another drone, or camera topics are exchanged** | land; look at the lenses and at the mounting. New obstacles on that side may not be seen, and false ones pile up there |
| `HARDLY ANY DEPTH in a camera's window (trusted share of its pixels: ...)` | fewer than 2 % of a window are trusted: too dark or bright, smeared or defective camera, blank walls, wrong mask | find the cause on the ground; directions without points are not known to be free |
| `cam0 and cam1 look 40 deg apart (expected about 90): check the calibration and the topic order` | wrong calibration or order of the topics | do not fly |
| `THE CALIBRATION FILE DOES NOT FIT THE CAMERAS ANY MORE: ...` | a camera was turned since the calibration, or the [lens terms](calibration_and_masks.md#lens-terms) of the calibration do not lie beside it (the message then says `No lens terms are used`); distances are wrong although they are trusted | land; look at the line `Calibration: ...` of the start and at the cameras; calibrate again ([alarm](calibration_and_masks.md#the-calibration-alarm)) |
| `THE CALIBRATION FILE MAY BE WRONG: its neighbouring cameras stand 0.242, 0.149, 0.242, 0.149 m apart ...` | a distance between two cameras in the file is more than 10 % off that of the drone (`camera_distance`, 0.15 m), or the four differ by more than 15 %. The distances to obstacles are wrong by the same factor, and the [calibration alarm](calibration_and_masks.md#the-calibration-alarm) does not see it | do not fly with this file: calibrate again |
| `Calibration alarm: the calibration file could NOT be checked since the start (... matches ...)` | after 30 seconds the cameras still have too little in common: **it is the file of another drone, or camera topics are exchanged**, or the pictures are dark, blank or covered | do not take off before the good line has come. 1. The line `Calibration: ...`: is it the file of this drone? 2. Compare the four lines `cam0 <- <topic>` with the cameras. 3. Light and lenses |
| `Calibration alarm: ONLY PARTLY CHECKED: nothing to compare for cam0 with cam1, cam1 with cam2: cam1 is covered, ... or TURNED BY MORE THAN 3 DEGREES ...` | two of the four pairs have nothing in common, the others fit | do not take off; in flight: land, unless darkness or a blank wall explains it. Clean the lens; if it is clean, calibrate again |
| `map_cloud: NO POSE of 'nxt3' in 'world' on /tf for 120 of the last 125 clouds ...` (every 30 s) | **[f10]** the pose of the drone does not come on `/tf` with this frame as its parent and this name, so the cloud cannot be [sorted into the map's voxels](map_cloud.md). It goes out as it was until 2026-12-24: beside a map builder with voxels of 0.1 m its stop points become obstacles in free air, and other drones are not taken out by the node | do not take off. Does the source of the pose run? Is the map's frame `world` (`map_frame`) and the drone's name `pointcloud_frame_id`? |
| `map_cloud: 9 of the last 125 clouds were LEFT OUT, because the pose of 'nxt3' for their stamp had not come ...` | **[f10]** the poses come, but late or in bursts: these clouds could not be sorted and were not sent (the map misses these updates; an unsorted cloud would mark points in free air). Once after a hiccup is harmless | if it comes again and again: find out why the poses are late (a busy computer, the pose source's rate) |
| `map_cloud: the map builder /map_builder_node_0 has voxels of 0.20 m, 10 points for an obstacle, frame 'world': the cloud is sorted into THESE from now on ...` | **[f10]** the map builder's own values differ from `map_voxel_size`, `map_min_points` or `map_frame` of this node; its values are used | write them into the settings, so that the first clouds fit as well |
| `map_cloud: the map builder ... does not say its voxel_size and min_points_per_voxel ...` | **[f10]** the map builder has other names for them; the node's own `map_voxel_size` and `map_min_points` count | set these two to the map builder's values |
| `map_cloud: the map builder ... does not say which drones it cuts out of the cloud (it has no swarm_frames): NO drone is taken out by this node` | **[f10]** a map builder without the fleet's list of drones: the node cannot know which drones it leaves in the cloud, and takes none out | if other drones fly and that map builder cuts them out in another way: name them in `other_drones` |
| `map_cloud: the map builder ... cuts no drone out of the cloud (its swarm_frames names none): this node takes none out either` | **[f10]** the map builder's list is empty: every other drone stands in the map as an obstacle | nothing, if that is meant; else give the planner its `swarm_frames` |
| `map_cloud: the map of ... is 20 x 20 x 6 m: the cloud is sorted up to ...` | **[f10]** the map builder's map has another size than `map_half_xy` and `map_half_z` say; its size is used | nothing. With `... more than this node sorts ...`: beyond 12 m to the sides or 6 m up and down the points that only end rays are not sorted |
| `map_cloud: ... takes ONE point in a voxel for an obstacle ...` | **[f10]** `min_points_per_voxel` (or `map_min_points`) is 1: every point that shall only end a ray is an obstacle there | set the map builder's `min_points_per_voxel` to 2 or more |
| `map_cloud is not used: it sorts the points that only end rays ..., and this cloud has none` | `map_cloud: "true"` with `f8`, `f7` or `safe_cloud:=false` | nothing; `map_cloud` works with `f10` (and `f9`) |
| `wait_for_pose: NO POSE of 'nxt3' has come on /tf since the start ...` | the pose source does not run, or it calls the drone by another name | do not take off: the map builder throws every cloud away. Start the odometry; compare the names (`ros2 topic echo /tf`) |
| `wait_for_pose: THE NEWEST POSE of 'nxt3' is 3.2 s OLDER than the cloud ...` | the pose source has stopped, or its clock is not that of the cameras | land: the map stands still. Then look at the odometry |
| `wait_for_pose: THE NEWEST POSE of 'nxt3' is 9.9 s NEWER than the cloud ...` | the stamps come from two clocks | do not fly: cloud and pose do not belong together. Set the clocks |
| `wait_for_pose: THE POSES of 'nxt3' COME TOO LATE: most clouds have waited 200 ms in vain ...` | they come more than about 0.3 s after the pictures, or less often than five times per second | do not fly: many clouds give no map. Look at the load of the computer and at the odometry |
| `SECOND LOOK: on. ...` **[f9]** | normal when `second_look: true` is set | about 7 ms more per set |
| `THE SECOND LOOK CANNOT RUN: ...` | `second_look` is on, but its engine is missing or does not run; `f9` without it flies | [install or build its engine](how_it_works.md#the-second-look), or `second_look: false` |
| `SECOND LOOK: OFF, although second_look is true ...`, `SECOND LOOK: second_look is not used, because engine_path names the engine ...` | `f8` or `f7` runs, which cannot do it; or `engine_path` is set | select `network:=f9`, or find out why [it does not run](engines.md#if-f9-cannot-run); take `engine_path` out |
| `UNKNOWN PARAMETER <name>: ... the setting has NO EFFECT`, `UNKNOWN ARGUMENT <name>: ...` | a typing error in a settings file or in the launch command, or a name of an older version | correct it before the flight ([parameters.md](parameters.md)) |
| `the parameters of this node are read at the start only: nothing has been changed ...` | the answer to `ros2 param set` | change the settings file or the launch command, then start the node again |
| `NOT FOR FLIGHTS: ...` | a setting for comparisons on the ground opens the map: `safe_cloud` off, with `f9` also `own_reading_rule` off or `covered_camera_voxel` 0, `safe_near_range` below 4, `safe_near_trust` above 0.15, `safe_sparse_cell` above 0.2, `range_max` below 10 m, `range_min` above 0.5 m, `point_stride` above 1 | set it back before you fly |
| `Body masks: ... HIDE 8 % OF THE VIEW (17 % of what lies 12 to 42 deg below the horizon) ...` | the mask is the common one (`fleet`, the default with `f8` and `f7`), that of another drone, too high, or old: the floor and low obstacles there have no points | set `body_mask:=own` (in the settings file: `body_mask_dir: ""`, no mask). A new mask is [hardly ever needed](calibration_and_masks.md#body-masks) |
| `Reported view: ... of the ... cones are missing` | masks hide the middle of a pair's view | check the masks |
| `Reported view (get_camera_info): camera_info_vfov_deg 0 needs the body masks` | set without a mask | leave `camera_info_vfov_deg` at 100.0 |
| `JPEG images: decoded by OpenCV, about 5 ms later (...)` | the package's decoder did not pass its check on this computer | same clouds; nothing urgent |

## Messages of others that belong to this node

| Message | Meaning |
|---|---|
| `TF Error ...` in the map builder's log | it has no pose for the time of the cloud, and throws the cloud away: wrong frame name or a late pose ([map_builder.md](map_builder.md#the-pose)) |
| `Unable to Register SHM Transport` (Fast DDS) | `/dev/shm` has less than about 20 MB free; the clouds go another way and come a few milliseconds later |
| `undefined reference to ...` during `colcon build` | an old build is in the way: delete `build/depth_estimation_ros2` in the workspace and build again |
