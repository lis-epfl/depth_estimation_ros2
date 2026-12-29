# Several drones among obstacles: what to set, and what was found

This page puts in one place what has to be set, on the drones and in `swarm-nxt`, so that **the other drones leave nothing in the map, the obstacles beside them stay in it, and nothing unsafe is called free**. Then it reports a study of
December 2026: five and six drones roaming among two boxes and two plates, simulated with the fleet's own planner and map builder. The reasons and the measurements behind the settings are in [map_cloud.md](map_cloud.md) and [f10.md](f10.md).

**Nothing of this has flown.** The settings were tested with the recorded flights of 18 and 24 December 2026 through the real node and the fleet's real map builder; the five-drone study is a simulation.

## The settings

The fleet's planner and map builder: `multi_agent_pkgs`, branch `swarm-nxt`, commit 36d6b6d (what `swarm-nxt` installs at the end of December 2026).

### In swarm-nxt

| Where | Set | Why |
|---|---|---|
| `ansible/drones_update.yml`, the line of `depth_estimation_ros2` | `version: "f10"` instead of `"main"`, as long as this version is only on the branch `f10`. Then run `drones_update.yml` | `main` is `f8`. Its uncertain points mark in voxels of 0.1 m, and it has no cure: in the flight of four drones an obstacle voxel within 0.6 m of another drone in 27.6 % of the clouds. The branch `f10` as it was until this version: 16.2 % |
| `ansible/inventory.ini`, or `group_vars/all` | `enable_depth=true` for every drone that flies (the default is `false`) | without it no depth node runs, and the map builder does not read clouds |
| `ansible/group_vars/all` | `pose_at_imu: true` (as it is), the same on every drone | the pose on `/tf` is then the pose of the IMU, which is the frame of the camera calibration: the clouds and the places of the other drones fit, and **no `body_from_calib`** is needed. With `false` the motion-capture body is used, which is turned by 2.5 to 5 degrees against the cameras on the fleet's drones: then [measure the turn](calibration_and_masks.md#measure-the-turn) and set `body_from_calib` on every drone |
| `ansible/inventory.ini` | every drone that is in the air stands in the list; a drone that is switched off has a `;` before its line, and `drones_preflight.yml` is run again for all | the map builder cuts out the drones of its `swarm_frames`, and this node takes out the same ones. A drone that is not in the list is an obstacle for the others; one that is in the list and silent costs the map builder time with every cloud |

### In the fleet's planner launch file (`omninxt_planner.launch.py`): leave it as it is

| Setting | Value | Note |
|---|---|---|
| `voxel_size`, `min_points_per_voxel` | `0.1`, `2` | the node asks the map builder for them and sorts its cloud into exactly these voxels. Other values work too, as long as the node's line `map_cloud: the map builder ... has voxels of ...` shows them |
| `drone_sphere_radius`, `_per_m`, `_max` | `0.30`, `0.05`, `0.55` | the map builder's own cut. With this node's cloud no reading that could mark is left inside it, so it has nothing to do any more: leave it |
| `gated_frames`, `tracked_topic` | as `swarm-nxt` sets them | a drone placed through relative localisation is taken out only while it is tracked. **Untracked, it stays in the cloud and stands in the map as an obstacle: that is the safe side** |
| `inflation_dist` | `0.4` | see [no margin beside obstacles](#what-goes-wrong-and-what-helps) |
| `potential_dist` | `0.6` | keep it: [what it does](#the-potential-field-around-obstacles) |

### In the depth node: the defaults, and nothing else

All of these are the defaults of this version. **The work is to make sure that no old entry in `config/calibration/drone_params.yaml` of a drone overrides them** ([Updating](changes.md#updating)).

| Parameter | Value | What it is for |
|---|---|---|
| `network` | no entry (= `f10`) | the log must say `Network: f10` |
| `map_cloud` | `"auto"` (= on with `f10`) | every voxel of the map gets either its readings (two or more: an obstacle) or one point (ends the rays, can never mark). Without it the stop points mark in free air |
| `other_drones`, `gated_drones`, `tracked_topic` | `["auto"]`, `["auto"]`, `"auto"` | the node takes out exactly the drones that the map builder cuts out, by the same rule |
| `drone_zone_side`, `drone_zone_along`, `drone_zone_d2` | `0.35`, `0.35`, `0.05` | the zone around another drone: 0.35 m beside the line of sight, 0.35 m + 0.05 x distance² before and behind its place. Readings in it end rays and do not mark. **Nothing is cleared for it:** an obstacle that is in the map stays in the map |
| `safe_cloud`, `own_reading_rule`, `trust_min` | `true`, `true`, `0.7` | every uncertain pixel gives a stop point at its safe distance: the map never calls a direction free behind it |
| `max_rate`, `max_rate_auto` | `15`, `true` | 15 clouds per second is what the map builder of December follows on the Orin, and it was the better pace in every test of this page |
| `pointcloud_frame_id` | the drone's name (`swarm-nxt` sets it) | the node needs its own pose on `/tf` under this name, in the frame `world` |
| `body_from_calib` | no entry, with `pose_at_imu: true` | see above |

### What the log must say before take-off

On every drone, after the start (`ros_logs -f`), besides the lines of the [list in the README](../README.md#before-you-fly):

```
Network: f10 (...)
map_cloud: the map builder /map_builder_node_0 has voxels of 0.10 m, 2 points for an obstacle, frame 'world': as set here
map_cloud: the map builder /map_builder_node_0 cuts out the drones 'nxt3', 'nxt6', 'nxt10' (its swarm_frames): these are the other drones here as well
map_cloud: 75 of 75 clouds sorted into the map's voxels (...); other drones taken out: 3.0 a cloud, ...        (every 5 s, with verbose: true)
```

- The drones named in the third line are all the other drones that will fly.
- With all drones in the air and tracked, "taken out" is their number. If it is lower, a drone is not tracked or its pose is older than 0.3 s: it then stands in the maps of the others as an obstacle, which blocks the way and is not dangerous.
- Never `map_cloud: NO POSE ...`, and never `NETWORK f10 CANNOT RUN` (then `f8` runs, which has no cure).

### What these settings gave on the recordings

The flight of four drones of 18 December (99 s, up to 4.8 m/s, 0.64 m apart at the closest) and the four flights of one drone past a box and a plate of 24 December, through the real node beside the fleet's real map builder ([all rows](map_cloud.md)):

| | with these settings (15 clouds per second) | branch `f10` before this version | `f8` as on `main` |
|---|---|---|---|
| clouds that leave an obstacle voxel within 0.6 m of another drone | **0 of 5,938** | 16.2 % | 27.6 % |
| clouds with an obstacle voxel in the space the drones flew through | 1.5 %, none within 2 m of the drone | 21.3 % (14.8 % within 2 m) | 10.9 % |
| the drone's own next second of flight free for the planner | 99.9 % | 94.7 % | 99.2 % |
| obstacles within 3 m of the drones: voxels occupied with / without the zones | the same 41.58 % | | |
| box and plate in the map (height steps occupied); moments with a way through the plate's axis | 100 %, 98.4 to 100 %; none | 100 %, 99.6 to 100 %; none | 100 %, 97.7 to 100 %; 0.5 % |

## Five drones among two boxes and two plates: a simulation

The question: five drones roam in the hall, the boxes (0.38 m square, 2.0 m tall) at (1, 1) and (-1, -1), the plates (0.5 m wide, 1.55 m tall) at (-1, 1) and (1, -1). Each drone flies to a goal on a circle of 2.8 m at a height of 1.0 or 1.5 m and gets a new
one when it comes within 0.5 m. Does that work, and what goes wrong?

**How it was studied.** The fleet's planner and map builder (36d6b6d) were built on a desktop computer and run with the drones' settings, one planner per drone, in real time:

- *Ideal sensor:* every drone knows the obstacles around it. The simulation gives the real four-drone flight of 18 December again: time to a goal 1.68 / 2.18 s (median / 95 %) against 1.68 / 2.20 s, closest pair 0.68 against 0.70 m.
- *Closed loop:* the real map builder builds each drone's map from clouds that have the cameras' real field of view (nothing straight above and below), this package's real cloud rule and `map_cloud` stage with the zones, 7 clouds per second, the map 0.12 to 0.14 s after the pictures. **The ranges are the true ones**: the
  network is not in this loop.
- *The network on such a scene:* the four obstacles and four drones were drawn into the real pictures of the empty-hall flight and went through the real network, the real node and the real map builder, without a planner. Drawn things are read with about half the scatter of the real box, so everything
  that hangs on range noise is too good by about a factor of 2.

One run of 5 to 10 minutes per case. No wind, exact positions of the other drones, the drones follow their trajectories exactly.

### What works

| | ideal sensor | closed loop, goals at 1.5 m | closed loop, goals at 1.0 m |
|---|---|---|---|
| closest pair of drones (centres) | 0.71 to 0.78 m (six drones: 0.69) | 0.72 m | 0.77 m |
| closest to an obstacle's surface | 0.42 m | 0.42 m | 0.42 m |
| goals per drone and minute | 33.5 to 34.8 (36.6 without obstacles) | 33.5 until the jam | 33.9 |
| a drone held up by unknown space | | once, 3.5 s, in 197 drone-minutes | |

- Nobody touched anything, with five and with six drones. The planner keeps 0.8 m between drones; it dips to 0.7 m by its own slack.
- A tracked drone left **no** obstacle voxel in another drone's map (0 in 2,329 maps looked at), only unknown patches.
- With the real network on the drawn scene: the four obstacles in every cloud (100 % of the height steps, never a way through); an obstacle voxel in the planned paths in 2.6 % of the clouds, none within 2 m of the drone; the drone's own next second free in 95 to 96 %, the rest unknown; drones whose place is known
  leave a voxel in 0.09 % of the clouds. The branch `f10` as it was before this version: a false voxel in 35.7 % of the clouds.
- The cloud 0.25 s late instead of 0.13 s made no difference.

### What goes wrong, and what helps

| Problem | How often, how bad | What helps |
|---|---|---|
| **Jams.** Three goals within 0.3 m of each other: the drones stop 0.5 to 0.6 m short of them (the planner keeps them 0.8 m apart, a goal counts as reached at 0.5 m), nobody gets a new goal, and within 7 to 13 s all five stand in one cluster for good | 3 times in about 93 minutes of roaming | in the program that sends the goals (the roaming loop of the fleet's window): a goal counts as reached at 1.0 m, new goals at least 1.2 m from the other drones' goals, and a new goal after 6 s without arrival. Simulated: 10 minutes without a jam with five and with six drones, and passes below 0.8 m fall from 37 to 63 per 10 minutes to 0 or 1 |
| **One silent planner stops all.** The others wait for its trajectory | tried: one of three stopped, the others stand 1.3 s later, for good | nothing in this package. A watchdog in the planner, or land the silent drone |
| **No margin beside obstacles.** The planner passes them 0.42 m from the surface at about 3 m/s (up to 4.4): the inflation is the drone's radius and nothing more. The real drones were 10 cm off their trajectory in the median and 24 to 28 cm in 1 of 100 moments | at every pass | a larger `inflation_dist`, or slower: with `path_vel` 2 instead of 4 the drones reach 29 % fewer goals. Neither was studied further |
| **The plates are flown over** at a goal height of 1.5 m: 0.6 to 0.75 m above their top, 12 to 14 % of the time above 2 m | 13 to 21 times in 10 minutes | goals at 1.0 m: never, and 0.2 % of the time above 2 m. Is the hall high enough, and is the motion capture good up there? |
| **A drone that is not tracked** (no relative localisation yet, or its pose older than 0.3 s) stands in the others' maps: with the real network a voxel at its place in 82 to 98 % of the clouds, a trail behind it, a lane between two obstacles closed in 3 to 12 % of the clouds | the first 2.5 s after take-off in the closed loop: about 2,000 such voxels per map, gone 5 s after the planner's start | this is the safe side: it blocks, it does not open. Take off one after the other, and start roaming only when every node reports all others as taken out |
| **The lanes get narrower.** Between a box and a plate 0.7 to 0.9 m are free in a perfect map; with the real network 0.5 to 0.7 m in the median, 0.4 to 0.5 m in 1 of 20 clouds, closed in 0.2 % (drawn things: expect about twice that) | all the time | nothing to set. The drones then go around or over. A fringe voxel 0.25 to 0.6 m beside an obstacle stands in 19 to 22 % of the clouds |
| **An obstacle that appears in another drone's zone** is not marked while that drone is before or behind it; it stays unknown, which the planner takes as blocked | not counted | nothing: it is marked as soon as the line of sight is free |
| **Nothing reacts to a depth node that has stopped.** The planner flies on with the last map | not simulated | [item 8 of the list](../README.md#before-you-fly): somebody watches the log |
| **The GPU is shared in flight.** On 18 December the depth of that day needed 80 to 85 ms per set in the air instead of 38 on the bench, and gave 11.4 to 12.4 clouds per second, each 0.19 to 0.25 s after its pictures | every flight with the visual odometry and relative localisation running | not measured with `f10`. 7 clouds per second, and a cloud 0.25 s late, were enough in the simulation |

### The potential field around obstacles

The map builder gives the free voxels within 0.6 m of an inflated obstacle a cost, and the planner's path avoids them where it can (`potential_dist: 0.6`). Five drones, ideal sensor, 10 minutes each:

| | off | 0.6 m, as set | 1.2 m |
|---|---|---|---|
| time within 0.5 m of an obstacle, of 3,000 drone-seconds | 165 s (a second run: 172 s) | 15 s | 3 s |
| typical closest point of a pass | 0.51 m | 0.65 m | 0.69 m |
| passes that come within 0.5 m | 45 % | 5 % | 5 % |
| closest ever | 0.42 m | 0.42 m | 0.43 m |
| passes over a plate / over a box (goals at 1.5 m) | 2 / 0 | 21 / 0 | 136 / 23 |
| goals per drone and minute | 33.5 | 34.8 | 31.2 |

**Keep it as it is.** It makes the typical pass wider and costs nothing; it does not change the closest pass (that is the inflation), and it is what sends the drones over the plates at 1.5 m. With goals at 1.0 m: 179 s against 24 s within 0.5 m. The planner's rule that
slows a drone down inside the field is switched off on the fleet (`path_vel_min` = `path_vel_max`); it was not tried.

### Tried in the replay, not adopted

- 25 clouds per second instead of 15: three times as many fringe voxels beside obstacles, nothing gained.
- `min_points_per_voxel: 3` in the map builder: half the fringe, false voxels in the paths 4.0 to 1.1 % of the clouds, the obstacles as before. Only with drawn things, whose ranges scatter less than real ones: **not a recommendation** before it has run on the recordings.

## What nobody has tested

- A flight. On 24 December the planner flew with a map that was given to it; the depth of this package was not in the loop of any flight with an obstacle in the volume.
- The network inside the planning loop: the closed loop used true ranges, the network's scene had no planner.
- Five or six real drones: the recording has four, in a hall without the box and the plate.
- More than one run per case of the simulation: the counts of rare events (jams, holds) are rough.
- `f10` beside the visual odometry and relative localisation on the Orin in flight.
