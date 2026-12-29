# depth_estimation_ros2

360-degree depth for a quadcopter with four fisheye cameras and a Jetson Orin NX (ROS 2 Humble).

The node takes one picture of each of the four cameras (a *set*), measures the distances all the way around the drone and publishes the
result as **one point cloud**. It needs no laser and no pose. The fleet's map builder reads the cloud, and the planner reads the map.

**The package holds four versions, and one flag selects the one that runs** ([how](#which-version-f10-f9-f8-or-f7)). **The default is `f10` since 2026-12-24**: it measures small things in the air, above all other drones, at their right distance, and gives up to 25 clouds per second
([its page](docs/f10.md)). **`f9`** (`network:=f9`) gives up to 30 clouds per second. **Neither of the two has flown yet.** They were tested on recordings and on the bench ([what was tested](docs/verification.md)).
**`f8`** (`network:=f8`) is the version that has flown, the default until then: 15 clouds per second. **These pages describe `f9`** and say where `f8` and `f7` differ; what is different with `f10`
stands in [docs/f10.md](docs/f10.md). Read [Before you fly](#before-you-fly) first.

- **View:** all the way around; from about 42 degrees below to 58 degrees above the horizon, 10 degrees more in the middle of each
  camera's view. Straight up and straight down it is blind.
- **Range:** 0.3 to 40 m, but the error grows with the distance. Of the readings that the node trusts, 3.8 % are off by more than 10 % up to 4 m, 16.2 % at 8 to 12 m,
  30.0 % at 12 to 20 m ([how this was measured](docs/performance.md#accuracy)). Beyond 20 m the error was not measured.
- **Speed** on the Orin NX (GPU at 612 MHz): the node can follow cameras with 30 sets per second. With the fleet's map builder as it is today it publishes **15 clouds per second**; with a repaired one that keeps up it goes to
  **30** by itself ([item 2](#before-you-fly)). A cloud is ready 33 ms after its pictures arrived (`f8`: about 100 ms); they arrive about 50 ms after they were taken.
- **Two kinds of points.** For every reading the node says how sure it is: its *trust*, from 0 to 1. From 0.7 on a reading is *trusted*. Readings give *measured* points. Where the node is unsure it can set a
  *safe* point, at the nearest distance the surface may have. A safe point measures nothing: it only keeps the map builder from marking that direction as free (from *clearing* it).
- **No point does not mean free.** Where the node cannot tell, there may be no point. A map builder that clears such directions needs
  the settings below.

## Which version: f10, f9, f8 or f7

| | `f10`, of 2026-12-24: **the default** | `f9`, of 2026-12-23 | `f8`, of 2026-12-21: the default until 2026-12-24 | `f7`, the first one |
|---|---|---|---|---|
| Choose it when | nothing else is set. It has not flown yet: first flights as in [Before you fly](#before-you-fly), item 10 | you want 30 clouds per second | you want the version that has flown | you repeat old results |
| GPU time per set, Orin NX at 612 MHz | 34.6 ms | 23.9 ms | 66.8 ms | 38.4 ms |
| Clouds per second | [25](docs/f10.md#the-default-and-how-to-go-back) with a repaired map builder that keeps up, else 15 | 15; 30 with a repaired map builder that keeps up | 15 | 25 |
| Near surfaces that are missed †: recorded flights / obstacles drawn into them / wires drawn into them | 0.6 / 0.3 / 5.3 % | 1.5 / 1.6 / 13.3 % | 2.6 / 12.5 / 37.1 % | not measured |
| Free space that ends too early ‡: flights / rooms with blank walls | 22.6 / 36.2 % (in the same test `f9`: 10.4 / 22.8) | 9.9 / 22.6 % | 8.6 / 15.7 % | not measured |
| Flight past a tall white box: sets (of 117) in which the map builder would look through it | 0 | 0 | 0 | 53 |
| Views of another drone with a false obstacle outside a 0.35 m sphere, up to 5 m § | 5.7 % (2.4) | 18.3 % (3.2) | 35.4 % (2.0) | not measured |
| Cloud rule, covered cameras noticed, the drone's own body mask | yes, with a cloud rule of its own | yes | no | no |

† Share of the directions to a surface inside 4 m that have no point, or one behind the surface. ‡ Here `f8` is better: `f9` keeps the drone farther away from some things than necessary. [All numbers](docs/performance.md). § In brackets: the same without a drone there. This holds when the drone's frame agrees with its cameras; with the frames of the fleet as they are it is 16.1, 44.1 and 43.0 % ([measure and correct it](docs/calibration_and_masks.md#measure-the-turn)).

**For one start**, on the command line:

```bash
ros2 launch depth_estimation_ros2 depth_estimation_omninxt.launch.py pointcloud_frame_id:=nxt3 network:=f9
```

**For good on one drone**, and always when `swarm-nxt` starts the node: write it into `config/calibration/drone_params.yaml` on the drone, then start the node again. Back to the default: delete the line.

```yaml
depth_estimation_node:
  ros__parameters:
    network: "f9"
```

**Then look at the log.** `Network: f9 (...)` and `Fast engine: self-test passed` must stand there, and nowhere `NETWORK f9 CANNOT RUN`: with that line `f8` runs in its place.

`f9` is more than another set of weights: the cloud rule, the check for covered cameras, the drone's own body mask, the pace that follows the map builder and the quicker node come with it. With `f8` and `f7` all this is off, and a
cloud holds the same points as in the version of 2026-12-21. Some things are new for all three, above all warnings, and the lens terms of a calibration in `config/calibration/` are now used ([the whole list](docs/changes.md#new-for-all-networks)).

## Before you fly

Go through this list before every first flight of the day and after every update. **For a flight of several drones with `f10`, go through [docs/fleet_flight.md](docs/fleet_flight.md) as well**: what to set in `swarm-nxt` so that the drones get this version at all, and the lines that the log must show. It is written for `f9`. With `f8` and `f7` it holds as well, with these differences: the body mask is the common one (item 3: better set
`body_mask:=own`), there is no `own_reading_rule` (item 4) and no limit `max_rate` (item 2: they are slower than the cameras anyway), and a covered lens is not named: only `HARDLY ANY DEPTH` comes, and the
uncertain readings behind it stay in the cloud (item 7).

1. **The calibration belongs to THIS drone, is younger than the last work on its cameras, and has its lens terms.** ([more](docs/calibration_and_masks.md))
   - The line `Calibration: <file> + lens terms <file>` at the start names both files. **Look at the path:** a file in `config/calibration/` of this package wins over a newer one in
     `~/vio_calib/current/`, where the fleet's self-calibration puts it. With a file that was half a year old, 27 % of the trusted readings inside 5 m were more than 10 % too far (8.5 % with the right file).
     The lens terms are the second file of the fleet's self-calibration (`flight_stiffness.env`). It must lie beside the first: without it distances are 7 to 17 % off.
   - **Before every flight wait for the complete line `Calibration alarm: The calibration file fits the cameras (Rows shifted by ...)`.** It comes 12 to 20 s after the start. If the line goes on with
     `as far as their rows tell it`, a camera that was turned sideways has not been checked yet: keep waiting. **If the complete line does not come, do not take off**: the file has not been checked. It may be the
     file of another drone, two camera topics may be exchanged, or it is too dark, the walls are blank, or lenses are covered.
   - `ONLY PARTLY CHECKED ...` **is not the good line**: the camera that it names is covered, or it was turned by more than 3 degrees. Do not take off.
   - **Do not fly after** `THE CALIBRATION FILE DOES NOT FIT THE CAMERAS ANY MORE` or `THE CALIBRATION FILE MAY BE WRONG`.
   - "Fits" is no proof. A camera that was turned sideways by 0.3 degrees or less is often not noticed: its distances inside 5 m are then about 10 % off. When in doubt, calibrate again.
   - *Calibrate again* means: fly once **without the depth** (in the inventory `enable_cameras=true enable_depth=false`; the planner's map is then empty, so by hand or in an empty room), after 20 seconds of standing still on
     the ground. Then run `ansible-playbook drones_selfcalib.yml -e selfcalib_window=600` in the folder `ansible` of `swarm-nxt` (600 seconds: the whole flight; without it only the first 90 count), and start everything again.

2. **The map builder is ready for the clouds.** ([why, and the patches](docs/map_builder.md)) The items of this point were tested with the fleet's `multi_agent_pkgs` of 24 April 2026 (commit c8e606a). **The drones have a newer one since 11 December 2026: voxels of 0.1 m, two points for an obstacle.
   With it the clouds of this package need `map_cloud`** (the next point, and [docs/map_cloud.md](docs/map_cloud.md)); `f8` and `f9` have no such cure and mark points in free air there.
   - **`f10`: the cloud is sorted into the map's voxels (`map_cloud`, on by itself).** It needs the drone's pose on `/tf`, in the map builder's frame and under the name `pointcloud_frame_id`, which is what the map builder uses itself. After the start the log must say
     `map_cloud: the map builder /map_builder_node_0 has voxels of 0.10 m, 2 points for an obstacle, frame 'world': as set here` and name the drones that it cuts out; with `verbose: true` every 5 s `map_cloud: 125 of 125 clouds sorted ...`. **Do not take off after `map_cloud: NO POSE ...`**: without the pose the
     cloud goes out as it was until 24 December, and this map builder then marks points in free air (in the flight of four drones of 18 December: an obstacle voxel in free space in 21 % of the clouds, within 2 m of the drone in 15 %; 5 % of the drone's own next second of flight blocked).
   - **Look up two of its settings on the running drone** (in a terminal on the drone; `_0` = its place in the list `[drones]` of the inventory, counted from 0: **not** the 3 of `nxt3`. `ros2 node list` shows the name). `ros2 param get /map_builder_node_0 voxel_size` (April: 0.2): `covered_camera_voxel` of this node must be the same number.
     `ros2 param get /map_builder_node_0 min_points_per_voxel` (April: 10): with 8 or less, single safe points can become false obstacles, above all on the side of a covered camera.
   - **Cure its faults first.** The fleet's map builder can end in the middle of a flight. The planner then flies on with the last map, and it can stand still for 2 seconds or more ([why](docs/map_builder.md#first-two-faults-of-its-own)). The estimate is 2 of 100 flights of 5 minutes (seen once in tests with
     the clouds of 9 such flights). It can also wait for ever at the start (`NO MAP BUILDER` in the log): then start it again on the ground. A few lines cure both: `docs/map_builder_faults.patch`. **`drones_update.yml` takes them out again**, so put them into
     your own `multi_agent_pkgs` ([how](docs/map_builder.md#first-two-faults-of-its-own)). **The node asks the map builder whether they are in.** If not, it writes `IT CAN END IN FLIGHT` (once, soon after the start) and stays at 15 clouds per second: with twice as many this end would come twice as often.
   - **Leave `max_rate` at 15 and `max_rate_auto` on.** The cameras send 30 sets per second. The node starts with 15 clouds per second. When the map builder is cured and every cloud has got its map in time for 2 seconds, it sends one for every set; as soon as the map
     builder falls behind, it goes back to 15. On the Orin NX the map builder of April needed 24 ms per cloud: 30 clouds per second, none lost. Beside four or more busy programs, in one small room that the map did not know yet, and with two drones in its list that
     send no pose, the node stayed at 15. **Never set `max_rate:=0`**: there it lost up to 38 % of the clouds, and the map was 0.3 to 0.4 s old. Check: after `source ~/ros2_swarmnxt_ws/install/setup.bash` the command `ros2 topic hz /agent_0/voxel_grid` (0 = its place in the inventory, as above) must show the rate of the clouds.
   - **Take drones that are switched off or not tracked out of the planner's list `swarm_frames`** (`swarm-nxt`: all drones of the inventory; put a `;` before the line of such a drone and
     run `drones_preflight.yml` again **for all**, because the places of the others change). The map builder waits 20 ms for each of them, with every cloud. With two, 15 clouds per second only just fit (63 of 67 ms). With a third one, or when other programs keep the processor busy, the map is up to 0.8 s old, and up to 15 % of the obstacles near the drone are missing in it (otherwise 1 %).

3. **The body mask is the drone's own one, or none** (launch argument `body_mask`; the default `auto` means exactly that with `f9`, and `fleet` with `f8` and `f7`). Never use the common mask
   `fleet` with `f9`: with it 6 to 22 % of the floor within 4 m has no points, and the map builder clears it. The line `Body masks: ...` at the start says how much
   of the view is hidden: a good mask hides less than 1 %. After work on the cameras or the propeller guard
   fly without one: `body_mask:=none` ([more](docs/calibration_and_masks.md#body-masks)).

4. **`safe_cloud`, `own_reading_rule` and `trust_min: 0.7` stay as they are.** The rule decides pixel by pixel between the reading and a safe point. Without it near obstacles vanish from the map:
   obstacles drawn into pictures of flights stayed open in 13 % of their directions, with it in 0.4 %. `safe_cloud:=false` switches the rule off as well.

5. **The drone's pose fits the clouds.** *Names:* `pointcloud_frame_id` is the drone's frame in the transform tree (for example `nxt3`), and the
   planner's `agent_frame` is the same name. The launch file of `swarm-nxt` does this. With the planner's own default (`agent_0`) the
   map builder throws a part of the clouds away, because it has no pose for them yet.
   - **Does the pose come from the onboard odometry instead of the motion capture? Then write `wait_for_pose: true` into `config/calibration/drone_params.yaml`** (it is no launch argument). That pose arrives after the cloud, and the map builder throws most clouds away:
     361 of 450 in a test (at the pace of `f8`: 2). With this setting the node holds a cloud until its pose has come, 0.2 s at most: 0 of 450 lost in the same test, 1 of 180 on a busy computer. Check on the ground: the log must say `wait_for_pose: the poses of 'nxt3' come` and no warning after it, and every cloud must give a map (`ros2 topic hz`, item 2). It has not flown yet. Leave it off with the motion capture ([why, and what it cannot do](docs/map_builder.md#wait-for-the-pose)).
   - **The motion-capture body must be aligned with the calibration.** On the fleet's drones it was turned by 2.5 to 5 degrees: an obstacle 4 m away then stands 0.2 to 0.35 m beside its place in the map, and the cut that takes another drone out of the cloud sits beside that drone: **the main cause of false obstacles beside other drones** (`f9`: 29 % of the moments, 1 % when corrected).
     Correct the body in the motion-capture software, or set `body_from_calib`: [measure it in two minutes](docs/calibration_and_masks.md#measure-the-turn) with a second drone.

6. **Wait for the start, then look at the cloud.** The log must say `Network: f9`, `Fast engine: self-test passed`, `Safe cloud: ...` and `Ready`, then every 5 seconds the rate, the good line of the calibration (item 1), and, with the default `max_rate`, a line `Map builder /map_builder_node_...` (item 2; `it is gone` means that none is there); nowhere `NO MAP`. For
   up to 2 seconds after their start the cameras send white, black or grey pictures. Then put the drone on a table and let somebody walk around it at 1 to 2 m: the
   points must follow, +x in front, +y on the left. If they come from another side, the calibration file or the order of the cameras is wrong. Points that stay close to
   the drone all the time are a dirty lens or a part of the drone.

7. **The four lenses are clean and uncovered.** A covered lens or a black picture is reported (`A PICTURE THAT SHOWS NOTHING`). The drone is then **blind on that side**; the other
   sides go on working. Land, and do not fly towards that side: a quarter of the obstacles there are marked free in the map. A fogged lens is reported as well (`A CAMERA PAIR MEASURES NEXT TO NOTHING`): that side is nearly blind and fills with false obstacles. Land. **A lens that is covered in part gives no message.** With half
   a picture black the drone's own place in the map was blocked in up to 43 % of the moments, and the fleet's planner can end on that ([why](docs/map_builder.md#the-drones-own-place)). Drops and dirt were not tested.

8. **Somebody or something watches the clouds in flight.** If a camera or the node stops, no more clouds come and the map stays as it is. The fleet's planner
   flies on with it: it does not look at the age of the map, and the map's time stamp is the time of sending, not of the pictures. Let the planner stop when no new map
   came for 0.5 s, or be ready to take over. The signs: the second of the two dots on the drone's card in the fleet's window (`Planner`) turns red 2 s after the last map, and the node writes `NO CLOUD for 1.2 s: <reason>`, or `NO MAP for 1.2 s ...` when only the maps stay away. **The window shows none of the node's messages.** They stand only in
   its log on the drone: keep `ros_logs -f` open there in a terminal. **Land. Never start the map builder again in
   flight** ([why](docs/map_builder.md#the-drones-own-place)).

9. **You know what the system cannot see**, and you have removed it or stay away from it. (It cannot be marked by hand: with the depth on, the fleet's map builder takes nothing but the clouds.)

   | What | How bad (share of its directions without a point, or with a point behind it) | What to do |
   |---|---|---|
   | Level cable, bar, railing, table edge **at the height of the cameras** | 30 to 37 %, a thin cable 65 %; no heading helps | remove it or stay away; fly clearly higher or lower; in front of such a place climb and sink slowly by 20 to 30 cm |
   | Level cable, bar, shelf **at another height**, running along or across the drone's heading | 26 % on average, thin cables far more (an upright bar: 1 %) | turned by about 30 degrees it is 6 %. But **the fleet's software holds heading 0**: [one value has to be changed first](docs/limits.md#level-bars-and-cables) |
   | Fence, railing or grid with gaps under 15 cm | gaps of 8 cm nearly all of it, 12 cm half, 20 cm 5 % | remove it or stay away |
   | Mirror, switched-off screen, glossy front | 46 to 80 %: the mirrored room is measured, with full trust | cover it or stay away |
   | Window pane | not tested; expect the view through it, not the pane | cover it or stay away |
   | Blank wall or ceiling in even light; pictures too bright | few points; a ceiling can look infinitely far | more light and texture; never brighter exposure |
   | Another drone that does not send its position | the map calls its place free in 23 % of the moments (with 30 clouds per second in 11 %), far more often when it flies faster than 2 m/s | every drone in the air sends its position (`swarm_frames` of the planner) |
   | Straight above and below; a plain ceiling seen steeply | **blind**: never a point; of such a ceiling a fifth to a third | climb and sink slowly, and not close under a plain ceiling |

   Numbers and conditions: [docs/limits.md](docs/limits.md). An option for thin wires, [the second look](docs/how_it_works.md#the-second-look), is off by default: it was never tried with a real wire.

10. **`f10`, the default, and `f9` were tested on recordings and on the bench, not in flight.** Fly one drone first, and keep the others on the version that has flown: `network: "f8"` in the settings file of each of them. Make the first flights slow, in a large room, with a pilot who can take
    over. What was tested and what was not: [docs/verification.md](docs/verification.md). (The numbers of this list for covered and fogged lenses and for steep plain ceilings were measured with the network before its last training.)

## Install

Needed: Jetson Orin NX 16 GB with JetPack 6.2.1 (CUDA 12.6, TensorRT 10.3 with its Python module), ROS 2 Humble, `libopencv-dev`,
`libyaml-cpp-dev`, and the camera driver [`oak_ffc_4p_driver_ros2`](https://github.com/lis-epfl/oak_ffc_4p_driver_ros2), set to send the four
cameras separately (`publish_cams_individually: true`). The playbook `drones_update.yml` of `swarm-nxt` does steps 1, 2 and 4.

```bash
# 1. get the package (add "-b f9" as long as f9 is only on the branch of that name: docs/changes.md, "Updating")
cd ~/ros2_swarmnxt_ws/src
git clone https://github.com/lis-epfl/depth_estimation_ros2

# 2. install the engines (the network, compiled for this GPU); they are part of the repository
cd depth_estimation_ros2
python3 scripts/download_models.py

# 3. the calibration of THIS drone. Leave this step out if ~/vio_calib/current/kalibr_imucam_chain.yaml exists: it is found by itself, with its lens terms
cp /path/to/kalibr_imucam_chain.yaml config/calibration/kalibr_imucam_chain.yaml
cp /path/to/flight_stiffness.env config/calibration/              # the lens terms that belong to it, if there are any

# 4. build (about 4 minutes)
cd ~/ros2_swarmnxt_ws
colcon build --symlink-install --packages-select depth_estimation_ros2
source install/setup.bash
ros2 pkg prefix depth_estimation_ros2          # must name THIS workspace: an older copy in another one would be started instead
```

**Always copy both files of the same calibration, and delete the older ones first.** The node looks for `flight_stiffness.env` or `lens_terms.env` in the folder of the calibration file, wherever that is
([lens terms](docs/calibration_and_masks.md#lens-terms)).

**After every update of the package run steps 2 and 4 again.** Without step 2 `f9` may not be able to run. Calibration and settings of the drone (`config/calibration/`)
are not touched by git. **Coming from an older version? Read [Updating](docs/changes.md#updating) BEFORE the update:** a mask that you made in `config/body_masks/<drone>` is overwritten, and old entries in
`config/calibration/drone_params.yaml` win over the new defaults: above all delete `lens_terms_file`, `body_mask_dir`, `safe_cloud`, `trust_min`, `refine_model`, `columns` and `depth_mode`, and look at what `network` says. Another computer than an Orin with TensorRT 10.3: see [docs/engines.md](docs/engines.md).

## Run

```bash
ros2 launch oak_ffc_4p_driver_ros2 oak_ffc_4p_driver_omninxt.launch.py                                 # the cameras
ros2 launch depth_estimation_ros2 depth_estimation_omninxt.launch.py pointcloud_frame_id:=nxt3         # the depth, on drone nxt3 (f8; the new version: + network:=f9)
```

`swarm-nxt` starts both when the drone's line in `ansible/inventory.ini` says `enable_depth=true`. The node's log is then read on the drone: `ros_logs -f` shows what comes from now on, `ros_logs --this-boot | grep depth_estimation_node` also the lines of the start (`~/logs/latest/*/launch.log` does not have them). Look at the cloud:

```bash
ros2 topic hz /depth/pointcloud/combined              # 15 per second, with f9 30 if a cured map builder keeps up; if it shows less, trust the rate in the node's log
ros2 topic delay /depth/pointcloud/combined           # age of a cloud: about 0.08 s (f8: 0.15 s)
```

In RViz or Foxglove show `/depth/pointcloud/combined`, and `/depth/pointcloud/safe_points` for the points that are only safe, not measured. A cloud has about 3 MB: too much for
WiFi at full rate, so use a cable or record a bag. Without cameras, on the bench: `ros2 run depth_estimation_ros2 fake_cameras c0.jpg c1.jpg c2.jpg c3.jpg` sends four pictures
again and again. (Do not judge the calibration by that: with the same pictures all the time its alarm can ring although the file is right.)

| Topic or service | What |
|---|---|
| `/depth/pointcloud/combined` (`PointCloud2`) | all points, x y z in metres, in the drone's frame, with the time stamp of the pictures |
| `/depth/pointcloud/safe_points` (`PointCloud2`) | only the safe points (they are in the combined cloud too) |
| `/oak_ffc_4p_driver_node/CAM_A..D/compressed` (`CompressedImage`) | input: four pictures with the same time stamp |
| `/depth_estimation_node/get_camera_info` (service) | the directions in which the node measures; the map builder clears only there |

All topics: [docs/parameters.md](docs/parameters.md#topics-and-service).

## The settings that matter

*Launch* settings go on the command line (`name:=value`). *File* settings go into `config/calibration/drone_params.yaml`, which belongs to
this drone and survives updates:

```yaml
depth_estimation_node:
  ros__parameters:
    trust_min: 0.7
    range_max: 20.0        # write the decimal point: 20 stops the node
```

The first line must be exactly this one, otherwise nothing in the file has an effect (the launch file then says so). Settings are read at the start only: after a change start the node again.

**When `swarm-nxt` starts the node there is no command line.** Write the launch settings into the same file then: `network: "f9"`, `max_rate: 15`, `fast_engine: true`, `calibration_file: "/path/to/file.yaml"`; instead of
`body_mask:=none` write `body_mask_dir: ""`. What stands in the file wins over the command line.

| Setting | Where | Default | What it does |
|---|---|---|---|
| `network` | launch, file | `f10` | **which version runs**: `f10`, `f9`, `f8` or `f7` ([above](#which-version-f10-f9-f8-or-f7)). Defaults that say "`f9`:" hold with `f9` and `f10` only |
| `pointcloud_frame_id` | launch | `drone_centroid` | name of the drone's frame in the transform tree: **set it to the drone's name** |
| `calibration_file` | launch | found by itself | the camera calibration of this drone: first `config/calibration/`, then `~/vio_calib/current/` |
| `body_mask` | launch | `auto` | what hides the drone's own parts: `own` = the drone's own mask or none; a name or a path = that mask. `auto` = `own` with `f9`, the common mask `fleet` with `f8` and `f7` |
| `max_rate` | launch | `f9`: `15`; else no limit | clouds per second at most, until the map builder is cured and has shown that it keeps up with one for every set (`max_rate_auto`). **Do not raise it by hand** |
| `safe_cloud`, `own_reading_rule` | launch, file | `true`; the rule: `f9`: `true` | safe points where the node is unsure; the rule decides pixel by pixel between reading and safe value. **Keep both on in flight** |
| `trust_min` | file | `0.7` | how sure the node must be (0 to 1) to use a reading away from edges. Higher: fewer points, more open directions |
| `range_min`, `range_max` | file | `0.3`, `40.0` | metres. Something nearer than `range_min` gives a point at `range_min`, behind it: never above 0.5. `range_max` never below 10: the map takes directions without a point for free |
| `body_from_calib` | file | none | 4 x 4 transform from the calibration's frame to the drone's frame, if the pose source uses another body frame ([why](docs/map_builder.md#the-pose)) |
| `covered_camera_voxel` | file | `f9`: `0.2` | must be the voxel size of the map builder in metres; used when a camera is covered |
| `fast_engine` | launch | `auto` | what happens if `f9` cannot run on this computer. `auto`: `f8` takes over; `true`: the node stops instead |

Every other parameter with its default: [docs/parameters.md](docs/parameters.md).

## What the log says

Good signs at the start: `Network: f9 (...)`, `Fast engine: self-test passed`, `Ready: points in frame ...`. Then every 5 seconds a line with the rate and the times (`verbose: true`, the default of the parameter files).

| Message | What it means | What to do |
|---|---|---|
| `NETWORK f9 CANNOT RUN: <reason>` | `f8` works instead: about 15 clouds per second, and less accurate | do not fly; run install steps 2 and 4 again ([more](docs/engines.md#if-f9-cannot-run)), or go back to `network:=f8` |
| `A PICTURE THAT SHOWS NOTHING (cam1)`, `A CAMERA PAIR MEASURES NEXT TO NOTHING` | lens covered, fogged or dirty, or no light: blind on that side. The second message alone can also mean that a camera was turned by a hit (two pairs), or that the calibration file belongs to another drone (three or four pairs) | land; look at the lenses, the light and the mounting of the cameras |
| `HARDLY ANY DEPTH in a camera's window` | fewer than 2 % of a camera's pixels are trusted: too dark or bright, dirty lens, blank walls, wrong mask | on the ground: find the cause. In flight: land |
| `THE NETWORK'S OUTPUT IS BROKEN` | the network returned no numbers; that set gives **no cloud** | land; restart the node; if it comes again, use `network:=f8` and report it |
| `map_cloud: NO POSE of 'nxt3' in 'world' on /tf for ... clouds` | `f10`: the cloud cannot be sorted into the map's voxels, because the drone's pose does not come on `/tf` under these two names. It goes out as it was until 24 December, and a map with voxels of 0.1 m marks points in free air | do not take off; find out why the pose is missing or how its frames are called (`map_frame`, `pointcloud_frame_id`): [docs/map_cloud.md](docs/map_cloud.md#the-pose) |
| `NO CLOUD for 1.2 s: <reason>`, `NO CLOUD yet: <reason>` | **no clouds**; the line names the silent camera or the step that is stuck. The map gets old | hold or land; check the camera, its cable and the driver; if the GPU hangs, restart the node |
| `NO MAP for 1.2 s from ...`, `NO MAP yet from ...`, `NO MAP BUILDER` | the clouds go out, but no maps come: the map builder has ended, it hangs, it does not run, or it has no pose of the drone. **The planner flies on with the last map** | in flight: hold or land, and never start the map builder again. On the ground: look at the pose, else start it again |
| `Map builder ...: IT CAN END IN FLIGHT ...` | the map builder does not say that its fault is cured; the node stays at 15 clouds per second | put `docs/map_builder_faults.patch` into it ([how](docs/map_builder.md#first-two-faults-of-its-own)) |
| `THE CALIBRATION FILE DOES NOT FIT THE CAMERAS ANY MORE` | a camera was turned since the calibration, or the lens terms are missing; distances are wrong | land; look at the line `Calibration: ...` and at the cameras; calibrate again |
| `THE CALIBRATION FILE MAY BE WRONG: its neighbouring cameras stand ...` | the cameras stand closer together or farther apart in the file than on the drone: distances to obstacles are wrong by the same factor, and the calibration alarm does not see it | do not fly; calibrate again |
| `Calibration alarm: the calibration file could NOT be checked since the start` | it is the file of another drone, two camera topics are exchanged, or the pictures are dark, blank or covered | do not take off. Is the file in the line `Calibration: ...` that of this drone? Is the order of the four topics right? Then look at light and lenses |
| `Calibration alarm: ONLY PARTLY CHECKED: ...` | the camera that it names is covered, or it was turned by more than 3 degrees | do not take off; in flight: land, unless darkness or a blank wall explains it |
| `UNKNOWN PARAMETER <name>`, `UNKNOWN ARGUMENT <name>` | a typing error, or a name of an older version: the setting has no effect | correct it before you fly |
| `cam2 (<topic>): cannot decode ...` or `... is cut off` | damaged picture; that set gives no cloud | now and then: harmless. Often: check cable and USB |
| `cam2 (<topic>): image is W x H, the calibration says ...` | the cameras run at another size than the calibration | use the size of the calibration (1280 x 800) |
| `cam0 and cam1 look 40 deg apart (expected about 90)` | wrong calibration file or wrong order of the topics | do not fly; correct it |
| `NOT FOR FLIGHTS: <setting>` | a setting that is made for comparisons on the ground opens the map | set it back |
| `Body masks: ... HIDE 8 % OF THE VIEW ...` | the mask was made for several drones or for other cameras, or it is old: a part of the floor has no points. With `f8` and `f7` the line comes at every start, because their default is the common mask | set `body_mask:=own` (in the settings file: `body_mask_dir: ""`, no mask). A new mask is hardly ever needed |
| `JPEG images: decoded by OpenCV` | the quick picture decoder does not work here; same clouds, about 5 ms later | nothing urgent |
| the node ends with `cannot open calibration file ...` and the like | a file is missing or damaged; the line names it | follow the line |

Fewer clouds than expected: is the GPU clock at 612 MHz while the node runs (`cat /sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu/cur_freq` says 612000000), does another program use the GPU, does `f9` run (`Network: f9`)? All messages: [docs/messages.md](docs/messages.md).

## Where everything else is

| Question | File |
|---|---|
| Every parameter, launch argument, topic | [docs/parameters.md](docs/parameters.md) |
| What the map builder and the planner must do, and why | [docs/map_builder.md](docs/map_builder.md) |
| **Several drones among obstacles: every setting in one place (swarm-nxt, planner, this node), and a simulation of five drones** | [docs/fleet_flight.md](docs/fleet_flight.md) |
| The map builder of December 2026 (voxels of 0.1 m, two points): the cloud that fits it, other drones, the tests on the recordings of 18 and 24 December | [docs/map_cloud.md](docs/map_cloud.md) |
| Calibration, body masks, settings for one drone | [docs/calibration_and_masks.md](docs/calibration_and_masks.md) |
| What it cannot see, with numbers | [docs/limits.md](docs/limits.md) |
| Every message and what to do | [docs/messages.md](docs/messages.md) |
| How fast, how accurate | [docs/performance.md](docs/performance.md) |
| How it works: network, cloud rule, covered camera, modes | [docs/how_it_works.md](docs/how_it_works.md) |
| Engines: build, check, other computers | [docs/engines.md](docs/engines.md) |
| Network `f10`: what is different | [docs/f10.md](docs/f10.md) |
| The refinement stage and its files | [docs/refinement.md](docs/refinement.md) |
| Tools: offline runs, obstacle check, masks | [docs/tools.md](docs/tools.md) |
| What was tested, what was not | [docs/verification.md](docs/verification.md) |
| What changed, and how to get the old behaviour back | [docs/changes.md](docs/changes.md) |

## Licence

The code is Apache-2.0. The network weights in `models/` are **CC BY-NC 4.0: non-commercial use only**, see [MODEL_LICENSE.md](MODEL_LICENSE.md).
