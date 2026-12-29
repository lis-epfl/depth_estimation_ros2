# The cloud for a map of small voxels

Since 11 December 2026 the fleet's map builder has voxels of 0.1 m and takes **two points** in a voxel for an obstacle. The clouds of this package were made for the map builder of April (voxels of 0.2 m, ten points). With
the new one their points that shall only end a ray become obstacles, and the halo of another drone is marked far outside the sphere that is cut out. **The node now sorts its cloud into the map's own voxels** (`map_cloud`, on with
`f10`). This page says why, what the node does, what it needs, and what was measured on the recordings of 18 and 24 December 2026.

**The tests of `f8`'s safe cloud, of `f9` and of `f10` that the other pages report "in the fleet's map" were made with the map builder of April** ([map_builder.md](map_builder.md), [f10.md](f10.md)). For the map builder that flies
now they do not hold; the numbers of this page replace them. `f8` and `f9` have no cure yet: [below](#f8-and-f9).

## The map builder that flies now

Read in `multi_agent_pkgs`, branch `swarm-nxt`, commit 36d6b6d of 23 December 2026 (`mapping_util/src/map_builder.cpp`, started with the values of `omninxt_planner.launch.py`):

| | April (c8e606a) | December (36d6b6d) |
|---|---|---|
| voxels | 0.2 m | **0.1 m**, a map of 10 x 10 x 4 m around the drone |
| points that count a voxel one step towards "obstacle" | 10 | **2** |
| counter of a voxel | -2 .. +10, obstacle from +1, free from -1 | **-2 .. +2**, the same limits; a voxel that enters the map starts at 0 = unknown, which the planner takes as blocked |
| a voxel with one point or more | ends the rays that clear free space | the same |
| other drones | a box along the line of sight | a sphere of 0.30 m + 0.05 x distance, at most 0.55 m, around the drone's place on `/tf`; its points still end rays. A drone of `gated_frames` only while `tracked_topic` lists it |
| time per cloud on the Orin NX | 24 ms | about 50 ms (the fleet's own measurement; [so not more than 15 to 20 clouds per second](#the-pace)) |

A replay of this map builder (`mapping_util`'s own ray code, the same counting) gives the maps that a drone published in the flight of 18 December in 99.1 % of the voxels, from the drone's own recorded clouds. And the real program, built
on a desktop computer and fed by the real node of this package, agrees with the replay in 99.65 % of the voxels ([end to end](#end-to-end-with-the-real-map-builder)).

## What goes wrong with the cloud as it was

`f10` gives every uncertain pixel a **stop point**: the place up to which the ray is free with 90 %. A stop point shall end the map's ray and nothing else. The node thinned them to one per cell of 0.14 m in the drone's own frame, so that
never ten of them fall into a voxel of 0.2 m. In a voxel of 0.1 m two of them are enough, and two neighbouring cells of the drone's frame often share one voxel of the map.

The flight of 18 December: four drones (`nxt1`, `nxt3`, `nxt6`, `nxt10`) for 99 s in one hall, at 1.6 m/s in the median and up to 4.8 m/s, 2.4 to 3.0 m apart in the median and 0.64 m at the closest, each placing the others through relative
localisation. All four recordings went through the map builder, each with its own pose from `/tf`:

| Cloud | clouds with an obstacle voxel in the space the drones flew through † | of them in mid-air ‡ | with one within 0.6 m of another drone | 0.6 to 1.2 m from it | the drone's own next second of flight: free for the planner (unknown / obstacle) |
|---|---|---|---|---|---|
| `f10` as it was until 24 December, 0.35 m around the other drones taken out | 21.3 % | 14.4 % | 16.2 % | 13.5 % | 94.7 % (3.9 / 1.4) |
| the same with the map builder's own sphere at the places it had (0.30 m + 0.05 x distance) | 20.7 % | 13.6 % | 8.0 % | 13.1 % | 94.6 % (3.9 / 1.5) |
| the same, stop points never mark (what a map builder could do) | 4.3 % | 3.1 % | 9.8 % | 3.8 % | 99.8 % (0.1 / 0.0) |
| **`f10` with `map_cloud`, the node of this version, 25 clouds per second** | **2.3 %** | **0.7 %** | **0.19 %** | 1.1 % | **99.9 %** (0.1 / 0.0) |
| **the same at the default 15 clouds per second** | **1.5 %** | **0.4 %** | **0.00 %** | 0.6 % | **99.9 %** (0.0 / 0.0) |
| `f8` as on `main`, 0.35 m taken out | 10.9 % | 9.2 % | 27.6 % | 10.1 % | 99.2 % (0.4 / 0.3) |
| what flew that day: `f7`, trusted readings only, 12.7 clouds per second, the map builder's own sphere | 0.8 % | 0.2 % | 0.2 % | 1.3 % | 100.0 % |
| the same, nothing taken out | 2.3 % | 1.2 % | 28.6 % | 2.1 % | 99.4 % (0.2 / 0.3) |

† Within 0.25 m of a place where one of the four drones was at some time of the flight, and farther than 0.6 m from every drone at that moment. Nothing stands there. None of these voxels was nearer than 2 m to the observing drone with
`map_cloud` (14.8 % of the clouds with the cloud as it was).
‡ More than 0.5 m from everything that stands still.

The two rows of this version: the recorded pictures and poses were sent in real time to the node, which ran beside the fleet's real map builder and took from it its voxels and its drones ([below](#end-to-end-with-the-real-map-builder)); the node's clouds then went through the replay, because the
map builder is too slow on a desktop processor to take them all.

**With `map_cloud`, at the default 15 clouds per second, not one of 5,938 clouds left an obstacle voxel within 0.6 m of another drone.** At 25 per second 19 of 9,848 did: one voxel, 0.44 m from a drone 1.3 m away, for 0.6 s. It was marked by two readings of a blob of a few pixels at the outline
of a second drone behind, 0.45 m beside the line of sight and so outside the zone (in an earlier run at this pace, with other picture sets left out, there was none). What is left 0.6 to 1.2 m from a drone (103 clouds at 25 per second, 36 at 15) is as much as with the cloud that flew that day (61 of
4,582). Three quarters or more of these voxels are farther than 4 m from the observing drone, where a surface is read up to 1 m off its place; what each of them is was not looked up.

## What the node does

With the drone's pose for the stamp of the pictures, every point of the cloud is put into the voxel of the map that it falls into (voxels of `map_voxel_size`, edges at multiples of it in `map_frame`, as the map builder has them):

- **A voxel with `map_min_points` readings or more keeps its readings.** The map builder counts it towards "obstacle", as before.
- **Every other voxel that holds something gets exactly one point, at its centre:** a single reading, the stop point of an uncertain pixel, a reading in another drone's zone, a keep point of a [covered camera](how_it_works.md#a-covered-or-black-camera). One point ends the map's
  rays in that voxel and can never mark it.
- A reading closer than 0.5 mm to a face of its voxel is moved into the voxel by that much. The map builder computes the voxel again, with 32-bit numbers, and a reading that it puts into the neighbouring voxel would make two points there together
  with that voxel's own one.
- Outside the part of the map around the drone (`map_half_xy`, `map_half_z`) the cloud stays as it was.

What a single point means for the map: **the voxel keeps what the map knows of it.** A voxel that was never seen stays unknown, and the planner does not fly through it. An obstacle stays one: no ray passes a voxel that holds a point. A voxel that the map has
called free stays free until readings mark it. That is the rule of a stop point since `f9`; the map builder of April kept it by its ten points, the one of December needs the node for it.

### The other drones

`f10` reads another drone within 0.2 m to the sides of its place, but the range of a reading scatters with the square of the distance (0.35 m are 0.39 pixels of the comparison at 4 m, 0.25 pixels at 5 m). Of 2.1 million readings on other drones in the
flight above, 99.8 % lay within 0.35 m of the drone's centre up to 2 m away, 97.0 % at 3 to 4 m, 84 % at 4 to 5 m and 65 % at 5 to 6 m. **So no sphere of 0.35 m takes a drone out that is more than 3 m away, whatever the network.** The readings that it
misses lie before and behind the drone, on the line of sight.

The node therefore takes out a **zone along the line of sight**: a reading within `drone_zone_side` (0.35 m) of the line from this drone through the other one's place, and within `drone_zone_along` + `drone_zone_d2` x distance² (0.35 m + 0.05 d²: 0.55 m
at 2 m, 1.15 m at 4 m) of that place along the line, is treated like a stop point. It ends rays and cannot mark. **Nothing is cleared for it:** an obstacle that stands in a zone and is in the map stays in the map; one that the map does not know yet is not marked while the other drone
is in front of or behind it, and stays unknown. In the flight above the voxels of everything that stands still within 3 m of the drones were occupied in the same 41.58 % of the cases with and without the zones.

- **Where the other drone is** comes from `/tf`, for the stamp of the pictures. Its pose arrives 25 ms after its own stamp (95 %: 55 ms; 30 poses per second) and the cloud is finished about 0.1 s after the pictures, so the pose for the stamp is there in 98 of 100 cases. Else the place is carried on in a
  straight line from the last two poses, for 0.15 s at most (then it was 5 to 8 cm off in the median, 13 to 20 cm in 1 of 100 cases). A drone whose newest pose is older than 0.3 s has no zone: it is marked like any obstacle.
- **Which drones** are taken out: those that the map builder takes out, and no other one. A reading in a zone cannot mark any more, so a drone that the map builder leaves in the cloud must stay in it here, or it would stand nowhere in the map. The node asks the map builder for `swarm_frames`,
  `gated_frames`, `tracked_topic` and `tracked_timeout_s` and follows the same rule: a drone of `gated_frames` has a zone only while the list on `tracked_topic` names it, and only for pictures taken after it was first named. **A drone that relative localisation does not track stays in the cloud and
  stands in the map as an obstacle.** Until the map builder has answered (the first seconds after it has started), and beside a map builder that has no such list or names nobody in it, the node takes no drone out. (For a test without a map builder: `other_drones: ["names"]` takes every frame on
  `/tf` that is named like this drone's with another number, `nxt3` -> `nxt1`, `nxt10`, ...; or name the frames.)
- The map builder's own sphere stays as it is. It finds nothing left to cut.

### The pose

The node hears `/tf` itself and takes the pose of `pointcloud_frame_id` in `map_frame` for the stamp of the pictures, between the two poses around it, exactly as the map builder's lookup does (compared with tf2 on 57,000 stamps: the same pose to the rounding of the numbers; a frame written
with a slash in front, a quaternion that is not of length one, a pose from the past and two poses of one stamp are taken as tf2 takes them). In the flight above that pose came 10 ms after its stamp, and the cloud is finished 0.1 s after it, so it is there. When it is not:

1. the cloud waits up to `map_pose_wait_ms` (15 ms); with [`wait_for_pose: true`](map_builder.md#wait-for-the-pose), which is for a pose source that is later than the cloud, up to 0.2 s;
2. then the pose is carried on from the last two poses, if the newest one is not more than 30 ms older than the pictures (a point 5 m away is then 2 to 4 cm off as a rule, which leaves the single points alone in their voxels);
3. **else the cloud is left out.** The map misses one update. An unsorted cloud would be worse: in one such case three unsorted clouds marked eleven voxels at a drone 0.9 m away, and they stayed occupied for 0.6 s.

In the four recordings of 18 December, sent at 30 clouds per second with the poses arriving as they had arrived on the drones: 15,434 clouds sorted, 17 of them with a carried pose, 30 left out (at 15 per second: 7,559 sorted, 6 carried, 15 left out). In the four flights of 24 December all 8,841 clouds were sorted with their own pose.

**Without any pose** (none for 0.3 s: the source of the poses does not run, or `map_frame` or the frame's name is wrong) the cloud goes out as it was until 24 December, and the node says so every 30 s: `map_cloud: NO POSE of 'nxt3' in 'world' on /tf for ... clouds`. **Do not fly with that line**
beside a map builder of December.

### What it asks the map builder

Three seconds after the node has found the map builder (the program that reads its clouds and publishes maps), it asks for its parameters and says what it got:

```
map_cloud: the map builder /map_builder_node_0 has voxels of 0.10 m, 2 points for an obstacle, frame 'world': as set here
map_cloud: the map builder /map_builder_node_0 cuts out the drones 'nxt3', 'nxt6', 'nxt10' (its swarm_frames): these are the other drones here as well
map_cloud: the map builder /map_builder_node_0 cuts out 'nxt3', 'nxt6', 'nxt10' only while relative localisation tracks them (its gated_frames, announced on '/nxt1/swarm_tf/tracked'): so does this node. ...
```

It also asks for the size of the map (`voxel_grid_range`) and sorts that far (it says so when the size is not the fleet's 10 x 10 x 4 m; 12 m to the sides and 6 m up and down at most). What the map builder says counts, also against the node's own parameters (then with a warning
that names the values, so that you can write them into the settings and the first clouds fit as well). A question without an answer is asked again every 3 s. A map builder that does not know these names, or none at all: the node's parameters, and no drone is taken out
(`map_cloud: the map builder ... does not say which drones it cuts out of the cloud ...: NO drone is taken out by this node`). If its list of drones is empty: `... cuts no drone out of the cloud (its swarm_frames names none): this node takes none out either`.

## Before you fly

1. The log at the start: `map_cloud: with the pose of '<frame>' in 'world' (/tf) the cloud is sorted into the map's voxels of 0.10 m: ...`, and a few seconds later the three lines above. The voxel size and the number of points must be the map builder's.
2. With `verbose: true`, every 5 s: `map_cloud: 125 of 125 clouds sorted into the map's voxels (0 of them with a pose that was carried on; 0 more left out for want of a pose; ...); other drones taken out: 3.0 a cloud, ...`. All clouds must be sorted. With the other drones in the air and
   tracked, "taken out" must be their number.
3. Never `map_cloud: NO POSE ...`, and not `... clouds were LEFT OUT` again and again (once after a hiccup of the pose's source is harmless).
4. Where the poses come from the motion capture, the drone's frame must agree with its cameras ([measure the turn](calibration_and_masks.md#measure-the-turn)): the zones are 0.35 m wide, and a frame that is turned by 3 degrees puts a drone 4 m away 0.2 m beside its place. (In the flight of
   18 December every drone placed the others through relative localisation: 5 to 8 cm off in the median, 10 to 17 cm in 1 of 20 cases.)

## Tested on the recordings of 24 December

One drone (`nxt3`), four flights of 107 to 178 s in the hall; the recorded pictures through the node of this version at its default pace of 15 clouds per second, beside the real map builder and with the recorded poses arriving as they had arrived, then through the replay of the map builder. The box is a square
column of 0.38 m, 2.0 m tall, of black and white foam tiles. The plate is a dark panel 0.5 m wide and 1.55 m tall, 3 to 4 cm thick, that people turn during the flights, also edge-on to the drone.

| Flight | the thing in the map: height steps of 0.1 m that hold an obstacle voxel | moments at which the planner's map shows a way through its axis | obstacle voxels in the space the drone flew through | own next second free for the planner (unknown / obstacle) |
|---|---|---|---|---|
| 1: empty hall, things at the sides | | | 0.0 % of the clouds | 99.1 % (0.9 / 0.0) |
| 2: box in the middle | box 100 % | 0.0 % | 0.0 % | 90.2 % (9.6 / 0.2) |
| 3: plate in the middle, turned by a person | plate 98.4 % | 0.0 % | 2.8 % § | 93.6 % (6.2 / 0.2) |
| 4: box and plate, carried in during the flight | box 100 %, plate 100 % | 0.0 % | 3.7 % § | 94.7 % (5.2 / 0.1) |

§ All of them in the seconds in which people walk through the hall to carry or turn the things (they are in the pictures): space that the drone flew through before or after. None in the 65 s of flight 4 before they come in.

The same four flights with other clouds (made with `depth_offline`, 25 clouds per second for `f10`, 15 for the others):

| Cloud | box: height steps occupied / clouds with a ray through it | plate: height steps occupied (flights 3 / 4) | plate: moments with a way through its axis in the planner's map | obstacle voxels in flown space, flights 1 / 2 | own next second free, flights 1 / 2 |
|---|---|---|---|---|---|
| `f10` as it was until 24 December | 100 % / 0.0 to 4.6 % | 99.6 / 100 % | 0.0 % | 2.4 / 19.8 % | 97.1 / 85.9 % |
| `f10` with `map_cloud` | 100 % / 0.0 to 3.5 % | 98.3 / 100 % | 0.0 % | 0.0 / 0.0 % | 99.1 / 90.1 % |
| `f8` as on `main` | 100 % / 5 to 14 % | 97.7 / 100 % | 0.5 % | 1.2 / 0.0 % | 99.1 / 90.3 % |
| `f7`, trusted readings only (what flew until 21 December) | 99.7 to 99.8 % / 56 to 70 % | 83.3 / 99.0 % | 11.0 % (at 3 to 5 m: 32 %) | 0.0 / 0.0 % | 99.1 / 90.3 % |

The unknown tenth of the drone's own path in flight 2 is the same with every cloud, also with trusted readings only: it does not come from the stop points. (These flights were flown with a map that was given to the planner, not with one from the cameras.)

## End to end with the real map builder

The fleet's map builder of December was built on a desktop computer and run beside the node of this version on all eight recordings, with the recorded `/tf` and the recorded lists of tracked drones, its settings those of the fleet's launch file. The node asked it for its voxels and its
drones ([the three lines](#what-it-asks-the-map-builder)) and took out what it takes out. On a desktop processor that map builder lacks its fast path and needs 0.1 s per cloud, so its own maps were compared in one run that it could follow: the recording of `nxt1` (18 December, the whole
flight) at 7.5 clouds per second, 845 clouds, 835 maps.

- Its maps against the replay of the same clouds: **99.65 % of the voxels in the same class** (free, unknown, obstacle; median per map, 5 % of the maps below 98.9 %). Of its obstacle voxels 99.85 % are in the replay, of the replay's 99.83 % in its maps.
- The drone's own next second of flight in its maps: 99.9 % free, 0.1 % unknown, 0.0 % obstacle.
- It threw one cloud away (its own lookup of the pose came too early: a cloud that the node had sorted with a carried pose) and found one drone's pose missing for two clouds; the node had taken that drone out already.

## What it costs

On the Orin NX at 612 MHz, the whole node, the cameras at 30 sets per second, the pose 100 times per second on `/tf`:

| | clouds per second | cloud and sending | from the last picture to the cloud (longest) | processor cores of the node |
|---|---|---|---|---|
| `map_cloud: "false"` | 15.0 | 4.5 ms | 42 ms (46) | 0.52 |
| `map_cloud`, no other drone | 15.0 | 9.3 ms | 47 ms (49) | 0.58 |
| `map_cloud`, five other drones 2 to 4 m away | 15.0 | 11.1 ms | 49 ms (51) | 0.61 |
| the node's own pace beside a map builder that keeps up (April's, which has voxels of 0.2 m and names no other drone) | 25.0 | 10.1 ms | 51 ms (59) | 0.92 |
| `max_rate:=0`, five other drones | 29.2 | 11.3 ms | 66 ms (83) | 1.15 |
| the same with `map_cloud: "false"` | 29.2 | 4.7 ms | 59 ms (78) | 0.97 |

The cloud comes 5 to 7 ms later; the pace is the same. The network itself needs 34.7 ms per set, as before. The package builds on the Orin, and its three new tests (`map_cloud_test`, `pose_store_test`, `tracked_drones_test`) pass there.

### The pace

`f10` can give 25 clouds per second, and the node sends them when the map builder says that it is [cured](map_builder.md#first-two-faults-of-its-own) and keeps up. The map builder of December says so, but by the fleet's own measurement it needs about 50 ms per cloud on the Orin: it keeps up
with 15 to 20. The node notices that (`max_rate_auto`) and stays at 15, which is the pace of the table above. Nothing has to be set.

## Limits

- **Not flown.** Everything here is recordings through the real programs.
- **One flight of four drones, one hall.** Six drones were not recorded. More drones mean more zones (0.4 ms each on the Orin, 16 at most) and more close passes; nothing else changes for the node.
- **Drones among obstacles were not recorded together**: the four drones flew in the hall without the box and the plate, the box and the plate were recorded with one drone. An obstacle that enters the map for the first time exactly behind or in front of another drone stays unknown (blocked for the
  planner, not marked) while that drone is on the line of sight.
- **A wrong obstacle voxel under single points stays.** A voxel that a cloud marked wrongly and that then gets one point per cloud is neither cleared nor marked again: it stays until a ray passes it. This is the map builder's rule for every point inside a drone's sphere as well.
- **A drone that sends no position, or is not tracked,** is marked like any other obstacle, with the delay described in [f10.md](f10.md#a-drone-that-does-not-send-its-position). So is every drone in the first seconds, until the map builder has told the node which drones it cuts out.
- **A pose source with fewer than 20 poses per second** cannot be carried on. With `wait_for_pose: true` every cloud waits for its pose (up to 0.2 s, in the thread that sends the clouds: at 25 clouds per second some sets are then left out); without it the clouds whose pose is late are
  left out, which can be most of them. The fleet's source (100 poses per second, 10 ms late) loses 1 cloud in 500.
- The separate clouds per camera (`publish_camera_pointclouds`) hold the readings only when `map_cloud` is on.
- A cloud that is published in the map's own frame (`pointcloud_frame_id` the same as `map_frame`, as in `config/depth_params.yaml`) is sorted as it is, and the node takes no other drone out of it: it does not know where the drone itself stands.
- **Surfaces 5 to 6 m away** are read up to 1 m off, and a voxel there needs only two readings: in 2 of 100 clouds a voxel in free space at that distance is an obstacle for a moment. Not one was nearer than 2 m.
- **Uncertain things in space that the map has called free** end the rays and are not marked until readings confirm them (two in a voxel). With the cloud as it was they were sometimes marked by accident, at their safe distance.
- The map's frame is turned against the room by the drone's own attitude error (0.9 to 2.0 degrees in the flight of 18 December, 3 to 6 cm in position). That is so with every cloud.

## f8 and f9

Their uncertain points were made for ten points per voxel as well. `f8` on `main`, in the flight of four drones with 0.35 m taken out: an obstacle voxel in flown space in 10.9 % of the clouds, one within 0.6 m of another drone in 27.6 %. **`map_cloud` does not work with `f8`**: its safe
points are no stop points (they continue the surfaces around them and are meant to mark), and the node says so and leaves the cloud as it is. With `f9` it can be switched on (`map_cloud: "true"`), but that was never run, and `f9` was not judged on these recordings. Until then: `f10` with `map_cloud`, or what flew on
18 December.

## Settings

All in the parameter file (`config/calibration/drone_params.yaml` for one drone); none is a launch argument.

| Parameter | Default | Meaning |
|---|---|---|
| `map_cloud` | `"auto"` | `"auto"`: on with `f10`. `"true"`: also with `f9`. `"false"`: the cloud as it was until 24 December |
| `map_frame` | `"world"` | the map's frame: the parent of the drone's pose on `/tf`. The map builder's `world_frame` is taken when it says one |
| `map_voxel_size`, `map_min_points` | `0.1`, `2` | the map builder's `voxel_size` and `min_points_per_voxel`. It is asked for them, and what it says counts |
| `map_half_xy`, `map_half_z` | `5.3`, `2.3` | metres around the drone that are sorted (the fleet's map: 10 x 10 x 4 m) |
| `map_pose_wait_ms` | `15.0` | so long a finished cloud waits for the pose of its stamp |
| `other_drones` | `["auto"]` | `"auto"`: the map builder's `swarm_frames`; none before it has answered or when it has no such list. Or the frames themselves; `["names"]`: every frame named like this drone's with another number; `["none"]`: no zones |
| `gated_drones`, `tracked_topic`, `tracked_timeout_s` | `["auto"]`, `"auto"`, `0.5` | the drones that have a zone only while relative localisation tracks them, and where they are listed: the map builder's `gated_frames`, `tracked_topic` and `tracked_timeout_s` |
| `drone_zone_side`, `drone_zone_along`, `drone_zone_d2` | `0.35`, `0.35`, `0.05` | the zone: metres beside the line of sight; metres before and behind the drone's place; and metres more per square metre of distance |

Tried and not taken: `drone_zone_d2: 0.03` (an obstacle voxel within 1.2 m of another drone in 1.1 % of the clouds instead of 0.7 %, in the replay with the offline tool's clouds); more readings needed for a far voxel (one cloud in 250 less with a false voxel in flown space, nothing else).

## Try it yourself

- `depth_offline --cloud node --map-poses <file>` gives the cloud that the node would send with these poses ([tools.md](tools.md#depth_offline-the-node-without-ros)): per picture set one line `x y z qx qy qz qw` of the drone in the map's frame, followed by `x y z` of every other drone, or `-` for a set without a
  pose.
- The three tests need no camera, no GPU and no ROS: `colcon build --packages-select depth_estimation_ros2 --cmake-args -DBUILD_MAP_CLOUD_TEST=ON`, then `map_cloud_test`, `pose_store_test` and `tracked_drones_test` in the build folder. The first one feeds made-up clouds to a model of the map builder's
  counting (32-bit transform, its rounding) and checks that it marks exactly the voxels that the readings alone would mark and that no voxel loses its point; the last one runs the node's list of tracked drones against the map builder's own code. An independent check of the same counting
  with points on and beside the voxel faces, map origins up to 3 km away and voxels of 0.02 to 0.2 m found no voxel that differs (thousands differ when the 0.5 mm are left out).
