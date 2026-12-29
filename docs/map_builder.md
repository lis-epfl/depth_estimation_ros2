# What the map builder and the planner must do

The depth node only publishes clouds. Whether an obstacle ends up in the drone's map is decided by the map builder that reads them. The page holds for every network of the package; where the numbers depend on it, `f9` or `f8` is named
([which version](../README.md#which-version-f10-f9-f8-or-f7)).

**For which version this page is true.** Everything here was read, measured and patched in the repository `multi_agent_pkgs` as of 24 April 2026 (commit c8e606a): the map builder `mapping_util` with voxels of 0.2 m, and the planner
`multi_agent_planner`. **Since 11 December 2026 the drones have a newer map builder** (branch `swarm-nxt`; read at commit 36d6b6d of 23 December): voxels of 0.1 m, **two** points for an obstacle, a counter from -2 to +2. **What it does with the clouds of this package, and what the node
does about it, is on a page of its own: [map_cloud.md](map_cloud.md).** The numbers of this page were not repeated with it. So before you trust a number or a patch from this page, look at the version on your drone. Its settings can be read while it runs (0 = the drone's place in the list `[drones]` of the inventory, counted from 0, not the 3 of `nxt3`; `ros2 node list` shows the name):

```bash
ros2 param get /map_builder_node_0 voxel_size
ros2 param get /map_builder_node_0 min_points_per_voxel
ros2 param get /map_builder_node_0 swarm_frames
```

| Setting | April | On your drone |
|---|---|---|
| `voxel_size` | 0.2 | write the same number into `covered_camera_voxel`. All percentages of this page are for 0.2 m. The [cloud rule](how_it_works.md#the-cloud-rule) itself holds for 0.1, 0.2 and 0.3 m ([test](performance.md#what-the-map-builder-gets)) |
| `min_points_per_voxel` | 10 | **with 8 or less, points that shall only stop a ray can become obstacles**: the stop points of the cloud rule, and the [keep points](how_it_works.md#a-covered-or-black-camera) of a covered camera (beside the drone with 6 points 1 voxel per cloud, with 5 points 8, with 4 points 33). With voxels of 0.1 m, 10 is too much: a voxel then gets a quarter of the points, and 95 % of the obstacle voxels are not yet in the map 0.3 s after the first sight (with 0.2 m: 54 to 68 %) |
| `swarm_frames` | `agent_0` | [only drones that fly](#the-pose): every name without a pose costs time |

And in its source, `mapping_util/src/map_builder.cpp`:

| Look for | Why |
|---|---|
| the queue length in `create_subscription<sensor_msgs::msg::PointCloud2>`, and the time per cloud | [it must be faster than the clouds](#it-must-be-faster-than-the-clouds) |
| are directions without any point cleared, or only the rays towards points? | in the second case a missing point is less dangerous, and points behind an object are the only danger |
| `size_t idx = i + j * dx + k * dxy` without a test of `i`, `j`, `k`, and `spin_until_future_complete` without a time limit | the [two faults](#first-two-faults-of-its-own) |

**A first test for such a version** †**:** replays of three flights with voxels of 0.1 m, 15 clouds per second and rays only towards the points. Obstacles above the floor, network `f8` → `f9`:

| Points that make a voxel an obstacle | voxels missing inside the map builder and marked free | free in the map that the planner gets (obstacles grown by 0.4 m) | not in the map 0.3 s after the first sight | false obstacle voxels at a moment |
|---|---|---|---|---|
| 10 | 16.9 → 15.6 % | 0.65 → 0.46 % | 96 → 94 % | 4.8 → 4.7 |
| 3 | 3.4 → **4.0 %** | 0.02 → 0.01 % | 83 → 76 % | 33 → 26 |
| 1 | 2.4 → **3.2 %** | 0.01 → 0.01 % | 73 → 65 % | 86 → **106** |

So if voxels of 0.1 m count from 1 to 3 points on, `f9` leaves 6 to 7 more of 1000 obstacle voxels open inside the map builder than `f8`: its clouds scatter less, and a wall touches fewer of the small voxels. In the
map that the planner gets there is no difference. (Most of these shares are no lost obstacles: a surface that is measured 5 cm off lies in the next voxel.) With rays in all directions the result for 10 points is the same.

How the map builder of April works: voxels of 0.2 m. Ten points in a voxel count one step towards "obstacle". From the drone a ray goes through every
direction that the depth node reports as seen. A voxel that holds a point stops the ray. Everything in front of it, and **every ray that no point
stops, is counted towards "free"**. So a missing point is not neutral: it opens the map.

Figures marked † were measured with the network before its last training. They describe the map builder, not the
network, and were not repeated.

## First: two faults of its own

Both are in the map builder itself (version c8e606a), whichever version of the depth node runs.

**It can end in flight.** When it counts the points of a voxel, a point that lies less than a millionth of a metre below the upper border of the map gets a layer that does not exist, and the program writes behind the end
of its memory. In recorded flights that happened about every 50 seconds at 15 clouds per second.
Mostly it hits bytes that nobody uses. When it hits the wrong ones, the map builder ends with `malloc(): invalid next size`. Then no new map comes, **the planner flies on with the last one**, and nothing starts the map builder
again. The depth node writes `NO MAP for 1.2 s` then. **Never start it again in flight: land first** ([why](#the-drones-own-place)). Then start the depth node again as well: after such an end its clouds came 8 ms later for 20 s (14 of 14 tests on the Orin NX), in an earlier test once 11 ms later until it was started again. In tests on a computer it ended once in 40,740 clouds, as many as 9 flights of 5 minutes have. The estimate from all such points in recorded flights, and from how many of the places behind the memory do harm, is lower: about 2 of 100 flights of 5 minutes at 15 clouds per second, and 4 of 100 at 30, because every cloud brings the same chance. One single point in the wrong place is enough (tested with the unchanged program, 8 of 8 times).

**Other programs can stand still with it:** whoever sends something to the dead map builder on the same computer can be held up, 2 seconds at a time, during the next 26 seconds. On the Orin NX that happened after 1 of 14 such ends (once 2.0 s), on a desktop computer after 10 of 34 (2 to 23 s in all). It hits the depth node (its clouds) and the planner (its own pose); the poses of the motion capture come over the network and are not held up. The cause is a fault of the library that ROS 2 sends with (Fast DDS, [issue 6569](https://github.com/eProsima/Fast-DDS/issues/6569)).

**A small settings file for the map builder prevents it:** with `config/map_builder_fastdds.xml` the others stop sending 3 seconds after its end instead of 20. In 32 such ends on the desktop computer nothing stood still (16 with this file, 16 with other files that hold the same 3 seconds; not tried on a drone). To use it, add this line in `multi_agent_planner/launch/omninxt_planner.launch.py` to the `Node(` of the map builder, and only there:

```python
additional_env={'FASTRTPS_DEFAULT_PROFILES_FILE': os.path.join(get_package_share_directory('depth_estimation_ros2'), 'config', 'map_builder_fastdds.xml')},
```

The next `drones_update.yml` removes this line again, and no message says so: put it into your own `multi_agent_pkgs`, like the patches below. On a computer without this package the launch file then ends with an error.

**It can wait for ever at the start.** It asks the depth node once which directions the cameras see. If the depth node ends or is started again before it has answered, no answer ever comes, and no map either (10 of 10 tests). The depth node writes `NO MAP BUILDER` after 10 seconds with clouds.
Without the patch: start the map builder again.

**[map_builder_faults.patch](map_builder_faults.patch)** (about 20 lines) leaves such points out, and asks again after 3 seconds. Otherwise the maps stay as they are: 1341 of 1350 were identical, the others differed in at most 13 of
50,000 voxels (a part of that is the program itself: with several threads it does not repeat exactly). In the folder `multi_agent_pkgs`:

```bash
patch -p1 < ../depth_estimation_ros2/docs/map_builder_faults.patch
```

Then build `mapping_util` again.

**The node asks whether the patch is in.** The patch gives the map builder a parameter with the name `border_fault_cured`, and the depth node looks for this name. If it is not there, the node says `IT CAN END IN FLIGHT` and never sends more than
15 clouds per second (`max_rate`). An update of the drone that takes the patch away takes the name away too. Is your map builder cured in another way? Then add the line `declare_parameter("border_fault_cured", true);` to it. Look for yourself:
`ros2 param get /map_builder_node_0 border_fault_cured`.

**The patches of this page fit commit c8e606a.** Try them with `patch --dry-run -p1 < ...` first. On a drone a patch lasts only until the next update: `drones_update.yml` checks `multi_agent_pkgs` out again, by force, at the commit
in `planner_version`. For good: put the change into the branch `swarm-nxt` of `multi_agent_pkgs` and raise `planner_version`.

## It must be faster than the clouds

The cameras of the fleet send 30 sets per second: a new one every 33 ms. The map builder works on the clouds one after the other. `mapping_util/src/map_builder.cpp` subscribes with
`pointcloud_topic_, 10`: up to 10 clouds wait in this queue, and it always takes the oldest one. As soon as a cloud takes longer than the time to the next one, the queue fills up and stays full. The map is then 0.3 to 0.5 s old, and clouds are lost.

**So with `f9` the node looks whether the map builder keeps up** (`max_rate_auto`, on by default). (`f8` cannot do more than 15 clouds per second.) It starts with 15 clouds per second (`max_rate`) and listens to the maps. When the map builder is [cured](#first-two-faults-of-its-own) and every cloud has got its map within 28 ms for 2 seconds, it leaves out one cloud as a test: if a map
comes all the same, the map builder is a whole cloud behind, and it stays at 15. Otherwise every set gives a cloud from then on. After three maps in a row that took longer than 32 ms, or when maps stay away, it is back at 15 within 0.2 s. After a try that lasted less than 10 s it waits
twice as long before the next one, one minute at most.

Measured on the Orin NX (GPU at 612 MHz): this node and the unchanged map builder of April (8 threads), eight made-up rooms in turn, 30 sets per second, 100 poses per second. With `map_builder_faults.patch` it needs the same time (24.0 ms). The first 3 seconds of every run are left out (3 ms more on average, single clouds up to 42 ms, none lost). The busy programs are stand-ins; the planner and the odometry did not run.

| Time that the map builder needs for one cloud | average | 95 % below |
|---|---|---|
| 30 clouds/s, drone standing | **23.9 ms** | 26.3 ms |
| 30 clouds/s, drone moving at 1.5 m/s | 20.9 ms | 23.6 ms |
| one small room alone, up to 83 % of the map never seen, by room | 30 to 39 ms | |
| estimate for three recorded flights: first second / later | 30 to 37 / 24 to 25 ms | later 26 to 33 ms |
| two drones in its list that send no pose | 63 ms | |
| beside 4 / 8 programs that keep a processor core busy each | 35 / 49 ms | |
| with the three patches of this page, 30 clouds/s, drone standing | 14.7 ms | 15.9 ms |

| Age of the newest map, counted from the arrival of the pictures: average (95 % below) | always 15 clouds/s | **default, with a cured map builder** (`max_rate_auto`) | always 30 clouds/s (`max_rate:=0`) |
|---|---|---|---|
| nothing else running | 87 (117) ms | **74 (89) ms**: 30 clouds/s, from 2 s after the start on | 74 (89) ms |
| 2 busy programs | 92 (122) ms | 87 (121) ms: 30 half of the time | 81 (96) ms |
| 4 busy programs | 113 (144) ms | 113 (145) ms: 15 | **276 (421) ms**, 2 % of the clouds lost |
| 8 busy programs | 130 (169) ms | 127 (165) ms: 15 | **444 (486) ms**, 38 % lost |
| the slowest of the eight rooms alone | 106 (136) ms | 106 (136) ms: 15 | **408 (433) ms**, 11 % lost |
| two drones in the list without a pose | 129 (159) ms | 129 (159) ms: 15 | not tried |
| the same beside 4 busy programs | **783 (851) ms**, 13 % lost | the same: 15 | not tried |

The time depends on how much of the map nobody has seen yet, because one step of the map builder works on every such voxel. With the default the map builder never lost a larger share of the clouds than with 15 per second, and the newest map was never more than 2 ms older than with 15 (average and 95 %; one single map by 30 ms). When other programs begin to work it is back at 15 within 0.3 to 5 s, and 4 to 8 s after they have ended it sends every set again. On a drone 49 ms come on top, the time from the picture to the computer. The fleet computer of these tests had an older map builder installed (14 February 2026, commit d367260): the same two faults, the same times, and all three patches fit.

What the rate is worth, in replays of recorded flights with these times:

| Obstacles nearer than 4 m, three flights | obstacle voxels missing in the map and marked free | from the first sight of an obstacle to its place in the map | false obstacle voxels at a moment |
|---|---|---|---|
| `f8`, 15 clouds/s | 0.84 to 0.91 % | 366 to 400 ms | 3.0 |
| `f9`, 15 clouds/s | 0.79 % | 333 ms | 1.3 |
| **`f9`, 30 clouds/s, 24 or 33 ms per cloud** | **0.52 %** | **200 ms** | 2.1 |
| always 30 clouds/s, 40 ms per cloud | **2.5 %** | 566 ms | 2.0 |
| two drones in the list without a pose, 15 clouds/s, 63 ms per cloud | 0.84 % | 366 ms | 1.3 |
| the same, 80 ms per cloud | **14.7 %** | 1099 ms | 1.1 |
| 30 clouds/s, all three patches | 0.41 % | 133 ms | 2.0 |

| The place of another drone inside 4 m, which does not send its position, is marked free (two flights) | share of the moments |
|---|---|
| `f8`, 15 clouds/s | 36 % |
| `f9`, 15 clouds/s | 23 % |
| **`f9`, 30 clouds/s, 22 to 30 ms per cloud** | **11 %** |
| always 30 clouds/s, 40 ms per cloud | **46 %** |

**What to do:** cure the [two faults](#first-two-faults-of-its-own), then nothing: leave `max_rate` at 15 and `max_rate_auto` on. **Never set `max_rate:=0`.** 30 clouds per second are twice the work for both programs: 2.9 instead of 1.5 of the 8 processor cores, 16.3 instead of
11.6 W ([what other programs notice of it](performance.md#what-30-clouds-per-second-cost-the-other-programs)). Look at the load once with everything running and the motors off (`jtop`). If it is too much: `max_rate_auto: false` in `config/calibration/drone_params.yaml` (it is no launch argument).

**What can be better in the map builder.** Two more patches lie beside this page. All three fit together. **None of them has flown.** In the folder `multi_agent_pkgs`:

```bash
patch -p1 < ../depth_estimation_ros2/docs/map_builder_fast.patch          # the same maps, sooner: 30 clouds per second beside two busy programs too (beside four or more: mostly 15)
patch -p1 < ../depth_estimation_ros2/docs/map_builder_new_voxels.patch    # fewer gaps in the maps; it has a price, see below
```

Then build `mapping_util` again. Nothing has to be set in the depth node. With the three patches a cloud takes 13 to 15 ms, in the slowest room 19 instead of 39 ms, and with two drones without a pose in the list 32 instead of 63 ms.

**[map_builder_fast.patch](map_builder_fast.patch)** (about 30 lines of `mapping_util/src/map_builder.cpp`):

1. The subscription keeps **1** cloud instead of 10: always the newest one.
2. Both `lookupTransform` calls for the drone **wait up to 0.1 s** for the pose. This belongs to 1: the queue of 10 also gave late poses time to arrive.
3. All other drones together get 15 ms to send their pose. Today every drone without a pose costs 20 ms.
4. A cloud without points is left out. Today it makes the whole view free.
5. Potential field: leave out the entries of its table that are 0 as whole numbers (170 of 250 at 0.6 m).
6. The step that grows unknown voxels: skip voxels inside a block of unknown voxels.
7. Cast the rays that clear the map in parallel.

As long as the poses arrive, the published maps are identical to the original's, byte for byte (20 real clouds and 6 made-up rooms with 1 to 8 threads; 450 maps of a flight with a second drone). A memory checker found no fault in 1350 clouds, with each patch alone and with all of them.

**[map_builder_new_voxels.patch](map_builder_new_voxels.patch)** (about 20 lines): when the drone moves, the map takes in new voxels at its edge. Today they start as *free*, although nobody has looked. With the patch they start as *unknown* where a camera
looks, until a ray has passed them or points have marked them.

In replays with a map builder without delay † this patch alone brings an obstacle into the map after 133 instead of 200 ms, and 0.54 instead of 0.70 % of the obstacle voxels are missing. With one covered camera, 0.03 instead of 26 % of the places of obstacles on that side are marked free.

The price: the planner treats unknown like blocked. Near the drone nothing changes (within 2 m 90.7 instead of 90.9 % of the voxels are free), but the edge of the map is closed more often. The path that was really flown in the next 3 s
would have been blocked at 2.0 % of the moments of one flight and 0.1 % of the other (before: 0 and 0.1 %).

**How to see whether it keeps up:** after `source ~/ros2_swarmnxt_ws/install/setup.bash` the command `ros2 topic hz /agent_0/voxel_grid` (0 = its place in the inventory) must show the same rate as `ros2 topic hz /depth/pointcloud/combined`.
The time stamp of the map does not show its age: the map builder writes the time of sending into it.

## The pose

For every cloud the map builder asks the transform tree for the drone's pose at the time of the pictures, and it does not wait: if the pose is not there
yet, the cloud is thrown away (`TF Error` in its log, at most once per second).

| Clouds lost, by the source of the pose (computed from recorded flights) | cloud 100 ms old | cloud 50 ms old |
|---|---|---|
| motion capture at 240 Hz, frame = the drone's name (what `swarm-nxt` uses) | 0 to 0.8 % | 0 to 0.8 % |
| the planner's own frame `agent_0` (default of the planner's launch file, 10 poses per second) | 2 % | **50 %** |
| the onboard visual odometry (68 to 76 ms late) | **55 to 66 %** | **100 %** |

On the drone a cloud is about 82 ms old when it is published: 49 ms from the camera to the computer and 33 ms in the node.

- **Set the planner's `agent_frame` to the drone's name**, the same name as `pointcloud_frame_id`. `swarm-nxt` does it.
- **With the onboard visual odometry** as the pose source, write `wait_for_pose: true` into `config/calibration/drone_params.yaml`. A quicker depth node makes late poses worse: the cloud is there before the pose. With this setting the node holds a
  finished cloud until a pose with its stamp or a later one has come. The map builder can stay as it is ([what it does, and what not](#wait-for-the-pose)).
- **Every drone in the list `swarm_frames` that has no pose** (switched off, not seen by the motion capture) costs 20 ms more per cloud: the map builder waits for each of them. `swarm-nxt` fills the list with all drones of the
  inventory. On the Orin NX with two such drones a cloud needs 63 ms: at 15 clouds per second (one every 67 ms) that just fits, and the map is 129 instead of 87 ms old. With 80 ms per cloud (a third such drone, or other busy programs) **it is 754 ms old**, and 15 % of
  the obstacle voxels near the drone are missing in it. With `f8` it is the same (815 ms, 16 %). Take them out of the list. `map_builder_fast.patch` limits the waiting to 15 ms for all of them together.
- **On a desktop computer** a test of node and map builder loses about a third of the clouds (`Lookup would require extrapolation into the future`): there the cloud is ready before the pose of the motion capture arrives. On a drone the
  cloud comes later and this does not happen. `wait_for_pose: true` cures it there too: 0 of 900 clouds lost.
- **The drone's frame can be turned against the calibration's frame.** The points are published in the frame of the calibration (the IMU: x forward, y left,
  z up). The motion-capture body of the fleet's drones was found turned by 2.5 to 5 degrees against it: 0.2 to 0.35 m at 4 m. `body_from_calib`
  (a 4 x 4 transform) corrects it, and [a small program measures it](calibration_and_masks.md#measure-the-turn). Better: define the motion-capture body so that it agrees.
  The sphere around another drone needs this most: it is cut out where the motion capture says that drone is.

### Wait for the pose

Write `wait_for_pose: true` into `config/calibration/drone_params.yaml` ([the form of this file](calibration_and_masks.md#settings-of-one-drone)) when the drone's pose comes late or seldom: from the onboard odometry, or 10 times per second. **Leave it off with the motion capture.** The node then listens on `/tf` for the frame of its clouds
(`pointcloud_frame_id`). A finished cloud goes out as soon as a pose with its stamp or a later one has come, after 0.2 s at the latest. The next picture sets are computed meanwhile, and the clouds keep their order.

Clouds that gave a map, and the age of the newest map on average. Measured on a computer with the fleet's own map builder: 450 clouds in 30 s, 40 ms for each map:

| Poses | clouds 150 ms old (`f8`) | 90 ms old (`f9`) | `f9` with `wait_for_pose: true` |
|---|---|---|---|
| one for every set, 64 to 167 ms late | 448, 232 ms | **89**, 414 ms | 450, 193 ms |
| the odometry of a recorded flight, 9 per second, 64 to 167 ms late | **104**, 499 ms | **0**, no map | 450, 289 ms |
| about 10 per second, sent at once (as the planner sends `agent_0`) | not measured | **372**, 172 ms (300 to 450, as the pictures happen to fall between the poses) | 450, 163 ms |
| the odometry of a second flight, 13 per second, 62 to 477 ms late (33 ms for each map) | **131**, 937 ms | **70**, 25 s without a map | 436, 279 ms |

What it does not do:

- **It knows one name, letter by letter.** If the planner's `agent_frame` is another one (`agent_0`), the map builder needs that pose as well, and this node does not hear it: make the names equal first. A pose called `/nxt3` is no pose of `nxt3`, for the map builder neither.
- The map cannot be younger than the pose. With 9 poses per second it is 289 ms old on average.
- **It hides clocks that differ by 0.1 to 0.3 s.** Without it the map builder throws every cloud away then, and you see it on the ground. With it the clouds wait for poses of another moment, the log says that all is well, and obstacles stand beside their places
  (0.2 s at 1 m/s: 0.2 m). Check: `ros2 topic echo /diagnostics` shows the waiting time once per second. A cloud that waits 0.1 s has a pose that came about 0.19 s after the pictures. If your odometry is quicker than that, set the clocks.
- When no pose comes, or its stamps come from another clock, the clouds do not wait, and the log says so ([messages.md](messages.md#clouds-come-but-look-out)). The map builder still throws them away.
- Only the cloud for the map waits. The safe points, the clouds per camera and the picture for debugging go out at once.

Why it is off: with the motion capture the pose is there before the cloud, and nothing is gained (the same clouds byte for byte, at the same time within the scatter of the tests; about 2 % of one core of a desktop computer, with the poses of ten drones as well). When the motion capture pauses for 0.1 to 0.4 s,
more clouds are used (444 instead of 413 of 450 in a test with 12 pauses and 40 ms for each map), but they stand in the map builder's queue in front of the next ones: for about 0.2 s after a pause the newest map is 25 to 80 ms older than without the setting (average of the 12; with 22 ms for each map less than 10 ms).

**Tested on a computer only, never on a drone.** The other way is a changed map builder (`map_builder_fast.patch`).

## The reported view

At its start the map builder calls `/depth_estimation_node/get_camera_info` once and clears only inside the cones it gets: four cones of 110 x 100
degrees, 8 degrees upwards. These fixed numbers fit a drone with its own body mask or none. A cone that reaches into directions no camera pair
sees would erase obstacles there.

Only for a drone that must fly with the common mask `fleet`, set `camera_info_vfov_deg: 0.0`. The node then works the view out from the calibration and
the masks. (Replay of two flights †: obstacle voxels within 4 m erased although they never left the map: 2.8 at a moment with `fleet` and the fixed numbers, 1.3
with the worked-out view, 1.3 with the drone's own masks and the fixed numbers.)

If the depth node is restarted with other masks, restart the map builder as well: it asks only once.

## No clouds, old map

If a camera, the driver or the depth node stops, no cloud comes. **The map stays as it was, and the planner uses it on and on.** It does not look at the map's
age. (A cloud *without points* would be worse: the map builder takes it for free space everywhere. Ten of them erased three quarters of a map. The node never sends one, and `map_builder_fast.patch` leaves them out.) Remedy in the planner: stop and hover when no new map came for 0.3 to 0.5 s. The depth node itself says it in its log
([messages.md](messages.md#no-clouds)).

**The sign to watch** is on the drone's card in the fleet's window (`drone_gui_ros2`): two dots, `Mapping` and `Planner` (their names show under the mouse). The second one, `Planner`, turns from green to red 2 s after the last new map: when the map builder
has ended, when no clouds come, and when the clouds are thrown away for a late pose. In the last case `Mapping` stays green, so it alone tells too little (read in the source, not tried).

## The drone's own place

If the drone's own voxel is blocked or unknown while the planner is active, the planner's list of path points is empty and it reads in front of it
(found in the source; a small test program with the same lines crashed; not seen in flight). It can happen within about 0.5 m of an obstacle. `swarm-nxt` already pins a version with a fix for a planner that
died at the start of planning; whether it covers this case was not checked. **It surely happens when the map builder is started again in flight**: in 5 of 5 tests the drone's own place was unknown for the first 0.4 to 2.6 s, and the planner's lines, run alone on these maps, crashed every time. So never start the map
builder again in flight, neither by hand nor by itself.

**The order of the cures:** first `map_builder_faults.patch`; then the planner (look whether the list is empty; hover when no new map came for 0.3 to 0.5 s or the own place is unknown); only then a map builder that starts again by itself.

The depth node helps where
it can: points of a covered camera no longer block the drone's own place ([how_it_works.md](how_it_works.md#a-covered-or-black-camera)).

## Settings of the map builder that were tried

| Setting | Effect in replays † | Advice |
|---|---|---|
| `voxel_min_val: -1` instead of `-2` (a cleared voxel becomes an obstacle one cloud earlier) | place of an unknown other drone marked free (`f9`, 24 ms per cloud): 23 → 6 % of the moments at 15 clouds/s, 11 → 3 % at 30 (`f8` 36 → 25 %). More false obstacle voxels: on three flights 1.7 / 1.5 / 3.0 → 2.9 / 2.2 / 4.4 at a moment † (`f8`: 3.6 / 4.3 / 4.3) | your choice: safer, but with about as many false obstacles as before |
| `min_points_per_voxel: 10` | stop points come one per 0.1 m, so about 8 per voxel: they stop rays and seldom mark an obstacle by themselves (about 1 voxel per cloud) | keep 10. With 8 or less, stop points become obstacles |
| `voxel_size: 0.2` | With 0.1 m this version of the map builder needs 10 to 16 times as long for a cloud (measured on a computer; estimate for the Orin NX: 0.4 to 0.9 s) | keep 0.2 with the map builder of April. With another size set `covered_camera_voxel` to it: with 0.1 m voxels and `covered_camera_voxel: 0.2` 1.7 % of the rays on the side of a covered camera slip through with every cloud, with 0.3 m voxels its points become a wall |
| `swarm_frames` (default only `agent_0`) | the map builder cuts known drones out of the cloud; unknown ones are obstacles | give all drones that fly, and only those: one without a pose costs 20 ms per cloud |
| `filter_radius` 0.45, `drone_depth_min` 0.4, `drone_depth_max` 1.2: how much is cut out around a known drone, to the sides, in front of it and behind it | smaller values keep more of a real obstacle beside a drone, but with the turned frames of today more of the drone stays as well. Moments with a false obstacle beside it (`f9`, one flight seen from both drones): 29 %, and 47 % with 0.35 for all three; with corrected frames 1 % and 3 %. With `f8`: 14 % and 25 %, corrected 1 % and 12 % | [correct the frames](calibration_and_masks.md#measure-the-turn) first; then 0.35 for all three is enough with `f9` and `f10`. **With `f8` leave these values as they are.** The planner's launch file sets `filter_radius` to a fixed number |
