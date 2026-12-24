# Calibration, body masks, settings of one drone

Figures marked † were measured with the network before its last training; they describe the calibration and the masks.

## The calibration file

One file per drone: `kalibr_imucam_chain.yaml`, the camera chain that the visual odometry uses too. The launch file takes the first of

1. the launch argument `calibration_file:=<path>`,
2. `config/calibration/kalibr_imucam_chain.yaml` in this package,
3. `~/vio_calib/current/kalibr_imucam_chain.yaml` (where the fleet's self-calibration puts it).

A forgotten copy in place 2 therefore wins over a newer file in place 3. The [lens terms](#lens-terms) are taken from the same folder. The log line `Calibration: <file> + lens terms <file>` names the files in use.

It holds `cam0` .. `cam3` in the order of the camera topics (CAM_A .. CAM_D), each with `intrinsics`, equidistant `distortion_coeffs`, `resolution` and
`T_imu_cam` (or `T_cam_imu`). Format: [config/calibration/README.md](../config/calibration/README.md). `example_kalibr_imucam_chain.yaml` there is an ideal rig to try the
node with; it is not a calibration.

**What the node checks:** numbers that cannot be right (not finite, a focal length that is not positive) stop it, and the message names the camera. Neighbouring
cameras that do not look about 90 degrees apart give a warning. A file in which the positions of the cameras are missing or not in metres is refused. If the cameras stand closer together or farther apart in the file than on the drone (by more than 10 %), it warns. In flight it compares the file with the pictures ([calibration alarm](#the-calibration-alarm)).

**Why it matters †.** The distance is worked out from very small shifts. If one camera is turned by 0.2 degrees against the file, 11 % of the pixels inside 4 m are more than
10 % too far; at 0.4 degrees it is 40 %, and the network trusts them as before. With a file that was half a year old, 27 % of the trusted readings inside 5 m of a flight of the same
drone were more than 10 % too far, against 8.5 % with the right file. On another drone a file that was only three hours old was bad as well (10.6 against 3.6 %).
Of seven files from an earlier flight, up to a day old, five were still good. For the rest of the flight that it was made from, a file stayed good.

**How to calibrate:** fly once without the depth (in the inventory of `swarm-nxt`: `enable_cameras=true enable_depth=false`; the planner's map is then empty, so fly by hand or in an empty room). Before the take-off the drone stands still for
20 seconds. Then run `ansible-playbook drones_selfcalib.yml -e selfcalib_window=600` in the folder `ansible`: 600 seconds take the whole flight, without this value only the first 90 count. A good result goes into `~/vio_calib/current/` by itself.

**So calibrate again** after every crash, hard landing, screw or cable work at the cameras, and when walls look bent or doubled in the cloud.

## The calibration alarm

Two neighbouring cameras must see the same point in the same row of their straightened pictures. And a point near the middle of a camera's view must have the same distance from both pairs of this camera. Once per second the node
looks at a few hundred such points and judges those of the last 10 seconds. If the rows disagree by more than 0.075 degrees, or the distances by more than 0.18 degrees of shift, in 8 looks one after the other, it writes

`THE CALIBRATION FILE DOES NOT FIT THE CAMERAS ANY MORE: distances can be wrong by 10 % and more, although the network trusts them.`

and repeats it every 10 seconds. If it is clear which camera was turned, it names the camera and the angle. **Land. Look at the cameras. Calibrate again, start the node again and wait for the good line.** Do not raise the limit instead.

**The good line** comes once, 12 to 20 seconds after the first pictures, also on the ground with the drone standing still: `Calibration alarm: The calibration file fits the cameras (Rows shifted by ...)`. If it goes on with
`as far as their rows tell it (too few places that three cameras see: ...)`, a camera that was turned sideways has not been checked yet: wait for the complete line. **Without the complete line the file has not been checked: do not take off.** It is the
file of another drone, camera topics are exchanged, it is too dark, the walls are blank, or lenses are covered. After 30 seconds the node says so: `the calibration file could NOT be checked since the start`. With the file of another drone and with exchanged topics
`A CAMERA PAIR MEASURES NEXT TO NOTHING` comes as well, for three or four pairs at once; one covered camera gives two.

**`ONLY PARTLY CHECKED: nothing to compare for cam0 with cam1, cam1 with cam2` is a warning.** cam1 is covered, or it was turned by more than 3 degrees (a hard hit, a wrong mounting): its two pairs find nothing in common any more, and only the two others can be
compared. It comes 10 to 14 seconds after the turn. Do not take off; in flight: land, unless darkness or a blank wall explains it. When all four pairs can be compared again, the good line comes after about 8 seconds.

The state is on `/diagnostics` as well. Nothing in the fleet's software reads this topic today: somebody has to look at the log. (To record it, add `/diagnostics` to the topics of your recorder.)

**How good it is**, on recordings of four drones over eight months:

- Outdated file: warning in 48 of 50 flights. In the other two it said "fits"; the trusted readings inside 5 m were then 2.5 % off (middle value), and 2.4 % of them more than 10 % too far.
- One camera turned by 0.5 to 3 degrees, about any axis: warning in 24 of 24 tests. When it names a camera, it is the right one.
- A camera turned in flight: warning after 14 seconds (95 %: 17).
- Right file: no warning in 61 minutes of 18 flights, nor in a second, independent count of 65 minutes. The highest value was 0.164 of 0.18 degrees, on the floor after a landing; on the same pictures the file made 45 minutes earlier stayed clearly lower. So the value also shows how good a calibration is, and a
  warning with a file that is "right" but weak is possible.
- If a **fresh** file gives the warning, that calibration is poor near the edge of the pictures: make it again, from a whole flight instead of 60 to 90 seconds (two cases point that way).

**What it does not see:**

- **a camera that was turned sideways a little** (about its vertical axis):

  | One camera turned sideways by | 0.2 degrees | 0.3 | 0.4 | 0.5 |
  |---|---|---|---|---|
  | seen in one look | 6 % | 60 % | 97 % | 99.9 % |
  | its distances inside 5 m are off by (middle value) | 6 to 7 % | 8 to 11 % | 11 to 14 % | not measured |
  | of all trusted readings inside 5 m, more than 10 % too far | 4 to 7 % | 10 to 19 % | 13 to 20 % | not measured |

  A camera that was tilted or rolled by 0.2 degrees is seen in 99 % of the looks.
- **the file of another drone**: then there is nothing to compare. The good line does not come (0 of 16 tests). The node cannot tell this case from darkness, blank walls or exchanged topics; after 30 seconds it names all of them. Only 1 to 15 % of the pixels are trusted, and most of what is left inside 5 m is too near;
- small faults: with files that were 3.5 to 4.5 % off it warned in 2 of 7 flights;
- **a wrong distance between two cameras in the file.** Tried with a file in which two of the four distances were 1.6 times too long: every obstacle that these two pairs saw was 1.6 times too far, trusted, and the alarm said "fits".
  So the node compares the four distances at the start with those of the drone (`camera_distance`, 0.15 m) and writes `THE CALIBRATION FILE MAY BE WRONG` if one is more than 10 % off, or if the longest is more than 15 % longer than the
  shortest. In good files of four drones each one is within 8 %. Smaller errors it cannot see, nor the file of another drone: the distances are alike.
- all four cameras turned together against the drone's body.

So "fits" is a good sign, not a proof. After a hit on a camera calibrate again in any case. The alarm only warns, no point of the cloud changes. Off: `calibration_alarm: false`.

## The frame of the points

The points come in the frame of the calibration: the IMU / body frame, x forward, y left, z up. `pointcloud_frame_id` only gives this frame its name. If the
pose of the drone belongs to a frame that is turned or shifted against it (a motion-capture body, for example), give the difference as
`body_from_calib` in the drone's settings: 16 numbers, row by row, a 4 x 4 transform that takes a point from the calibration's frame to the drone's frame.

```yaml
    # example: the drone's frame is turned by 3 degrees about z against the calibration's frame
    body_from_calib: [0.99863, 0.05234, 0.0, 0.0,   -0.05234, 0.99863, 0.0, 0.0,   0.0, 0.0, 1.0, 0.0,   0.0, 0.0, 0.0, 1.0]
```

An error of 2.5 to 5 degrees, as found on the fleet's drones, moves a point at 4 m by 0.2 to 0.35 m.

### Measure the turn

On the fleet's drones the motion-capture body is turned against the cameras, on each drone by another angle. An obstacle then stands beside its place in the map, and the cut that takes another drone out of the cloud sits beside that drone. **This is the main cause of false obstacles beside other drones**: with the cut of the April map builder they stand there in 29 % of the moments with `f9`, and in 1 % once the turn is corrected (one flight that both drones recorded, other drone up to 4 m away). With `f8` it falls from 14 to 1 %, with [`f10`](f10.md) from 14 to 0.4 %.
`scripts/measure_body_turn.py` measures the turn from the clouds, while another drone flies around this one:

1. Take `body_from_calib` out of the settings of this drone, if it is there, and start the depth node. This drone can stand on a table in the middle of the room.
2. In a terminal on this drone, or on a computer that gets its clouds by cable: `ros2 run depth_estimation_ros2 measure_body_turn.py nxt6`. `nxt6` is the frame of the **other** drone on `/tf`; several are possible. (`--cloud <topic>` if the cloud has another name, `--seconds 180` for more time.)
3. Fly the other drone around this one for two minutes: 0.7 to 4 m away, to all sides, above and below it, at least 1 m away from walls, the floor and people.
4. The program prints the line `body_from_calib: [...]`. Write it into `config/calibration/drone_params.yaml` of this drone, start the node again and measure once more: less than 0.5 degrees must be left.

It works with every network of this package. A recording of `/tf` and of the cloud does as well: play it with `ros2 bag play`. With fewer than 100 good views, or when the two halves of the measurement differ by more than 0.7 degrees, the program says `NOT SURE ENOUGH`.

**It belongs to the motion capture.** With positions from an odometry that gives the frame of the calibration (the IMU), leave `body_from_calib` out.

**How exact it is:** with made-up data and a known turn the error was 0.1 to 0.2 degrees. In 14 recorded flights of four drones its value lay 0.07 to 0.44 degrees from the turn measured in the pictures, once 0.76 (with 190 views). The value of one flight also served for the next one and for one five months later.

**Values from recordings of the fleet.** They hold only as long as nobody has defined the motion-capture body anew or moved the cameras (on `nxt3` the pitch changed from +3.0 to +1.0 degrees between June 4 and June 23), so measure once more before you rely on them:

| Drone | Recorded in 2026 on | Heading / pitch / roll | `body_from_calib` |
|---|---|---|---|
| `nxt1` | June 23 | +1.9 / +2.2 / +0.4 | `[0.99871, -0.03377, 0.03785, 0.012,   0.03400, 0.99941, -0.00539, 0.003,   -0.03765, 0.00667, 0.99927, 0.006,   0.0, 0.0, 0.0, 1.0]` |
| `nxt3` | June 23, December 4 | -3.1 / +1.0 / -1.8 | `[0.99835, 0.05401, 0.01955, 0.035,   -0.05457, 0.99807, 0.02968, -0.039,   -0.01791, -0.03070, 0.99937, -0.001,   0.0, 0.0, 0.0, 1.0]` |
| `nxt6` | June 23, December 4 | -1.4 / +0.7 / -3.5 | `[0.99963, 0.02334, 0.01382, -0.007,   -0.02415, 0.99783, 0.06122, 0.049,   -0.01236, -0.06153, 0.99803, -0.005,   0.0, 0.0, 0.0, 1.0]` |
| `nxt10` | June 3 and 4 | -0.5 / +1.6 / -1.9 | `[0.99958, 0.00730, 0.02810, 0.012,   -0.00824, 0.99941, 0.03330, -0.012,   -0.02784, -0.03351, 0.99905, 0.000,   0.0, 0.0, 0.0, 1.0]` |

## Lens terms

The fleet's self-calibration describes the four lenses with two files that belong together: `kalibr_imucam_chain.yaml` and a small file of lens terms, `flight_stiffness.env`. **Copy them together, into one folder.** The node looks beside
the calibration file for `flight_stiffness.env`, then for `lens_terms.env`, and says at the start what it found: `+ lens terms <file>` or `, without lens terms`. **Delete the files of the older calibration in that folder first**: lens terms that are left over there are used with the new calibration when it brings no
`flight_stiffness.env` of its own. In one test the distances were then wrong by 4 % at 1 m and by 15 % at 5 m (middle values).

The parameter `lens_terms_file` is only needed for a file with another name or place; `lens_terms_file: "none"` flies without. An older settings file that names the lens terms goes on working: **after a new calibration correct or delete that line**,
or the old lens terms are used with the new calibration.

Without them the distances inside 5 m were 7 to 17 % off (the middle value of 18 recordings of four drones), about a third of the readings more than 10 % too far, with nearly the same trust. The alarm rang in every recording. A calibration that was made without lens terms needs none.

`lens_theta_max` is optional: the radius of the picture circle of each lens. Without it the node uses the lens up to 103 degrees from its axis (`lens_fov_limit_deg`). It matters only near the edge of the lens.

## Body masks

Each camera sees the propeller guard in the lower part of its picture. A body mask hides it: one picture per camera, `cam0.png` .. `cam3.png`, in the size of the camera
pictures, 255 = keep, 0 = drone. On the fleet's airframe the guard lies 6 to 10 degrees below the view that is measured. **So a mask is hardly needed, and a mask that hides
too much is dangerous:** what it hides gives no points, and the map builder clears it.

| Floor within 4 m that has no point from any camera, drone in the air (18 flights, 188 sets) † | mask `fleet` | the drone's own mask | no mask |
|---|---|---|---|
| nxt1 | 14 % | 0.2 % | 0.2 % |
| nxt3 | 6 % | 0.2 % | 0.2 % |
| nxt6 | 21 % | 0.1 % | 0.1 % |
| nxt10 | 15 % | 0.2 % | 0.2 % |

Single flights with `fleet`: 6 to 22 %. Of the rays of the map builder 1.1 % went through the floor with `fleet` (nxt6: 2.5 %), otherwise 0.01 %.

In none of these flights did a part of the drone show up as a point that stays in place, with or without a mask. The mask `fleet` covers in every camera the rows in which the guard of
any drone appears; it is still the default with the networks `f8` and `f7`, because nothing shall change there without a word. The log warns of it at every start: **set `body_mask:=own`**.

**Which mask is used** (launch argument `body_mask`; the log line `Body masks: ...` says it):

| Value | Meaning |
|---|---|
| `auto` (default) | `own` with network `f9`, `fleet` with `f8` and `f7` |
| `own` | first the mask that was made on this drone, `config/calibration/body_masks/<name>`; then the one of the package, `config/body_masks/<name>` (nxt1, nxt3, nxt6, nxt10); then none. `<name>` is `pointcloud_frame_id` or the name of the computer |
| `none` | no mask |
| a name | the folder of that name, looked for in the same two places. A wrong name is an error |
| a path | that folder |

`body_mask_dir` in the drone's settings file wins over the launch argument. Delete an old entry there, or `auto` and `own` have no effect. When `swarm-nxt` starts the node there is no launch argument: write `body_mask_dir: ""` (no mask) or the path of a folder.

**How much a mask hides** stands in the same log line. The own masks of the four drones hide 0 to 0.4 % of the view, the mask `fleet` 4 to 9 %, the mask of another drone up to 8 %. From
1 % on the line is a warning: `Body masks: ... HIDE 8 % OF THE VIEW ...`. Then start with `body_mask:=own` or `none`.

**A new mask is hardly ever needed.** Without a mask nothing was missing in any of the flights above. With recordings of five flights of the fleet the program below called its own result weak every time (its masks would have hidden 0.4 to 50 % of the view), so nothing was changed. Make one
only for another airframe, or when close points stay at the same place around the drone in flight. Record a flight in which the drone moves
around (the scene must move behind the guard; a hover gives a wrong mask). Then, on the drone:

```bash
cd ~/ros2_swarmnxt_ws/src/depth_estimation_ros2
python3 scripts/make_body_masks.py --bag ~/bags/flight1 --calib config/calibration/kalibr_imucam_chain.yaml
```

(`--calib`: the file that the log line `Calibration: ...` names.) The masks go to `config/calibration/body_masks/<name of this computer>`; another name: `--drone nxt7`. The launch file
takes them from the next start on, and an update leaves them alone. **Look at `overlay.jpg` in that folder before you fly:** the guard and its clips must be red, and little else.
If the program does not find the guard well enough in a camera, it says so and writes to `<name>_check`, which is not used.

To see what a mask hides without starting the node (the line `the body masks hide ... % of the view`):

```bash
ros2 run depth_estimation_ros2 depth_offline --view 8 --calib <calibration file> --mask-dir <folder of the masks>
```

**After work on the cameras or the guard** fly without a mask: `body_mask_dir: ""` in the settings file. An old one can hide a part of the view. Deleting a mask of the package
does not last: the next update brings it back.

## Settings of one drone

`config/calibration/drone_params.yaml` is read after the package's parameter file. Git ignores it, so it survives updates. The most common entries:

```yaml
depth_estimation_node:
  ros__parameters:
    trust_min: 0.7
    range_max: 20.0
```

- An entry here **wins over the launch argument** of the same name. `network: "f9"` selects the new version for this drone, for good ([which version](../README.md#which-version-f10-f9-f8-or-f7)). Do not put `safe_cloud`, `depth_mode`, `columns` or `fast_engine` here unless you mean it for good.
- Write a decimal point where the default has one: `columns: 2` or `range_max: 20` stops the node, `2.0` and `20.0` are right.
- With `colcon build --symlink-install` the launch files find this file in the source folder without a new build; without that option build again after adding it.
