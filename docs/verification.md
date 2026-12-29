# What was tested, and what was not

All tests of this page were made with network `f9` and its settings ([which version](../README.md#which-version-f10-f9-f8-or-f7)), unless another network is named. That nothing has changed for `f8` and `f7` is a
[test of its own](#f8-and-f7-the-clouds-of-the-version-before).

**Not tested: a flight.** `f9` has not flown. Also not tested:

- the node with real cameras on a drone (all bench tests used picture files, sent like the camera driver sends them);
- **the map builder and planner that `swarm-nxt` installs on the drones** (`multi_agent_pkgs` commit abc64cc): all tests used the versions of 24 April and 14 February 2026 ([map_builder.md](map_builder.md));
- the planner and the odometry beside 30 clouds per second: stand-ins took their place;
- the planner on the drone with these clouds;
- a real level cable or wire near the drone: all numbers about wires and bars come from drawn or rendered ones. A heading other than 0, which the fleet's software does not allow today;
- the accuracy of the finished engine on the Orin itself with real pictures: it was compared on 173 rendered sets. The tests with real pictures ran the same 8-bit network on a computer;
- what the zeros in 26 layers of `f9` cost in accuracy: there is no second training that differs in nothing else;
- real obstacles and wires near the drone in greater number: the large gains come from obstacles and wires that were drawn into pictures;
- window panes; rain, fog, snow; drops or dirt on a lens; a camera that sends the same picture again and again; a dark flight with real pictures (darkness was made by calculation);
- the patches for the map builder in flight ([map_builder.md](map_builder.md)). On a computer they ran through 1350 clouds of two flights under a memory checker, without a fault.

Everything below was done on recordings, with rendered pictures or on the bench. "Desktop" = a computer with an RTX graphics card, "Orin" = Jetson Orin NX 16 GB, JetPack 6.2.1, GPU at 612 MHz.

## Accuracy and safety of the network

| Test | Result |
|---|---|
| 531 picture pairs with measured distances, 21 recordings, 16 places. Nobody had used them for training or for a choice before | [performance.md](performance.md#accuracy) |
| Flight past a tall white box, 117 sets, not used for training: does a ray of the map builder get through the box? | in 0 of 117 sets (`f8` with the safe cloud: 0; `f7`: 53) |
| Bars, cables, fences, pasted near objects, blank walls | [limits.md](limits.md) |
| 38 indoor scenes with mirrors, glass and screens † | [limits.md](limits.md#mirrors-screens-glass) |
| Standard engine of `f7` (16-bit numbers, desktop) against the network in its original program (PyTorch) | 0.2 % (real pictures) to 0.7 % (rendered) of the pixels differ by more than 10 % |

† with the network of 2026-12-22, afternoon, before its last training. All other rows: the final weights of `f9`, finished on 2026-12-22.

## The cloud rule

| Test | Result |
|---|---|
| Two programs written independently (C++ and Python), 125 sets, 5 settings | same number of points, positions within 4 micrometres |
| `own_reading_rule: false` against the version before the rule | the same clouds, bit for bit; 420 combinations of older settings as well |
| The quick form in the node against the simple one: 3885 clouds, 825 million points | no difference |
| The geometry against formulas written a second time from the calibration alone: 5 calibrations, 4 pairs, pictures whose colours carry their own place, made-up rooms with exact distances | every pixel is taken from the right place of the camera picture (mean error 0.008 pixels, largest 0.09); distances: median error 0.02 %, 99.9 % below 1.4 %, no direction with more than 0.24 %; all 5.5 million points lie on the ray of their pixel. The same for the second look. The node itself, fed with rendered pictures: 95 to 98 % of the points within 2 % of a surface, 0.03 % more than 10 % behind every surface |
| Values that are no numbers, infinite, negative; 81 broken sets | no crash, no point that is not a number |
| Every trusted reading nearer than 4 m in 40 random scenes (1.1 million) | each one has a point, none of them farther away than the reading |
| Rays of the map builder through real surfaces, counted with a second, independent program (302 sets, ten random positions of the voxels for each) | fewer than with `f8` in all seven groups of pictures; in the flights only while the drone stands on the floor, in the air as many: [performance.md](performance.md#what-the-map-builder-gets) |
| Replay of three recorded flights through a copy of the fleet's map builder. Compared with the real program over 900 clouds: 0.04 % of the voxels differ, by rounding; the ages of the maps agree within 3 ms. A second copy, written independently, differs in 0.2 % of the voxels | [map_builder.md](map_builder.md), [how_it_works.md](how_it_works.md#the-cloud-rule) |

## The node

| Test | Result |
|---|---|
| A fresh copy of the repository on the Orin: `download_models.py`, `colcon build`, launch file | works as written in the [README](../README.md#install); the build takes 3 to 4 minutes |
| 10 minutes at 30 sets per second on the Orin, `max_rate:=0` | 18,000 clouds of 18,000 sets. Each of the 8 picture sets gave the same cloud every time, bit for bit. 33 ms from the pictures to the cloud at its reader, the same in every minute (99.9 % below 38 ms, longest 48 ms). Memory constant, 78 °C |
| One set 1000 times on the Orin | the same result every time, 23.9 ms on average, longest 25.1 ms |
| The option `second_look` on the Orin, 600 runs (weights shortly before the end of their training) | the same result every time; self-test passed; 31.1 ms per set, with the final weights too |
| 4 and 8 endless programs beside the node | 0 and 3 of 500 sets skipped |
| Pictures that are late, missing, sent twice, exchanged or damaged, 26 kinds of trouble; about 1400 clouds | every cloud holds the pictures of its own time stamp; a damaged set gives no cloud and an error line; no false alarm |
| The same with programs that watch every access to memory and every pair of threads, and with random delays in all threads: 6,900 clouds, 385 starts and stops, 29,133 damaged pictures | no fault left in the node, no cloud with a picture of another set |
| `max_rate` on the Orin, 30 sets per second with the default of 15 | 180 clouds of 360 sets, all 66.7 ms apart, bit for bit those of a run without the limit. Every second set damaged: 75 clouds of the 75 good sets |
| **Node and the fleet's real map builder together on the Orin**, 30 sets per second, eight made-up rooms, drone standing and moving | the unchanged map builder of April: 15 clouds per second, 375 of 375 gave a map; every set (`max_rate:=0`) 750 of 750, 23.9 and 20.9 ms per cloud. With `map_builder_faults.patch` and the default settings: 30 per second from 2.3 s after the start on, 867 of 867; newest map 74 instead of 87 ms old |
| `max_rate_auto` on the Orin beside 0, 2, 4, 6 and 8 programs that keep a processor core busy each; loads that come and go; the slowest room alone (39 ms per cloud); two drones without a pose (63 ms); poses that pause or come too late | never a larger share of the clouds lost than with 15 per second; the newest map never more than 2 ms older than with 15 (average and 95 %). In the slowest room and with the two drones 15 per second to the end, not one try ([numbers](map_builder.md#it-must-be-faster-than-the-clouds)) |
| **10 minutes with the default settings**: node and repaired map builder on the Orin, 30 sets per second, drone moving, no other programs | 17,966 clouds, 17,966 maps; every set gives a cloud from 2.2 s after the start to the end; 21 ms per cloud (95 % below 24, longest 30), newest map 71 ms old (longest 98). Memory and the GPU's 612 MHz constant, 79 °C |
| Node and repaired map builder on the Orin with the fleet's recorder (its options and list of topics, into the memory), no other programs, 22 s | 627 of 627 clouds gave a map, newest map 76 ms old (75 without the recorder); with April's unchanged map builder 330 of 330 at 15 per second |
| Node and map builder on the Orin beside a program that needs the GPU for 3 or 7 ms of every 33 ms | 3 ms: 30 clouds per second, none lost. 7 ms: the node stays at 15 and says why |
| The node's question whether the map builder is cured, on the Orin, default settings, 30 sets per second (before the last changes to the warnings; those were tested as in the next row) | not cured (April's map builder, and the one of the fleet computer): 15 clouds per second to the end, `IT CAN END IN FLIGHT` 1.1 s after the first picture. Cured: 30 per second from 2.3 s on, 716 of 716 maps. Map builder ended in the middle (14 times): `NO MAP` after 1.0 to 1.2 s, 15 clouds per second again within 0.1 s; 13 times no cloud lost, once everything stood still for 2 s ([why](map_builder.md#first-two-faults-of-its-own)). Stopped for 4 s: `NO MAP` after 1.1 s, `MAPS AGAIN`, 30 per second 4 s later |
| The warnings about the maps (desktop computer, real node): a map builder that waits for ever at its start; two map builders; a repaired one that ends and an unrepaired one that starts 1 s later; one that ends before its first map; maps that come only every 4 s; 19 pauses of the pictures of 1.0 to 1.25 s | `NO MAP BUILDER` after 10 s; `NO MAP` 1.2 s after the end of the first of the two; never more than 15 clouds per second for the unrepaired one; `NO MAP` in every gap; no false one after a pause |
| The same on a computer, with the map builder made slower on purpose, and in a simulation | 9 to 23 ms per cloud: 30 clouds per second from the third second on, none lost. 32 to 90 ms: 15 per second, not one wrong try (84 simulated cases; real node at 45, 64 and 66 ms). No map builder, another drone's, two of them, a recorder, one that is killed and started again: as intended. The clouds are the same bit for bit |
| Quick picture decoder against OpenCV: 604 recorded and 545 made-up pictures on a computer, 895 on the Orin, about 4300 damaged ones | the same pixels, bit for bit; nothing written outside the wanted part |
| The times once more, with other sending and reading programs and the picture times of two real flights (network before its last training) | 300 of 600 sets with the default limit, 66.7 ms apart; 34.9 ms after the last picture, longest 37.7; without the limit 600 of 600 |
| The whole chain on a computer: recorded pictures with the delays of the cameras, the node with its launch file, the map builder of April with its faults cured and as slow as on the Orin | 15 clouds per second: 450 of 450 maps, 129 ms after the exposure (95 %: 141). 30 per second with all [three patches](map_builder.md): 900 of 900, 109 ms |
| Start and stop, three times | ready after 1.8 s, ends within 0.3 s |
| One covered camera, 15 parts of recorded flights | the drone's own place is blocked in 13 % of the moments, as with free cameras (98 % without the cure) |
| The same with a second program and other moments, 12 parts | one black picture: own place not free in 2 % of the moments (87 % without the cure). **One half of a picture black: no message;** own place not free in 40 to 43 % with a sharp edge, 2 to 4 % with a soft one |
| One fogged lens (blurred pictures), the same 15 parts | reported every time; the drone's own place is not free in 19 % of the moments (29 % without the cure), [with more false obstacles on that side](how_it_works.md#a-covered-or-black-camera). In 2,325 sets of normal flight no false alarm |

## The cloud for a map of small voxels

[map_cloud.md](map_cloud.md) holds the numbers. What they rest on:

- **Recordings, not flights:** one flight of four drones (18 December 2026, 99 s judged, all four drones' own recordings) and four flights of one drone with a box and a thin plate (24 December). They were used as tests only; nothing was trained or tuned on them
  except the three numbers of the zone, which were chosen on the four-drone flight itself.
- **The real node:** the recorded pictures and the recorded `/tf` were sent to the node of this version in real time, each message when it had arrived on the drone (the pictures 85 ms after their stamp, so that the cloud is finished 0.1 s after the pictures, as on the Orin), beside the fleet's real map builder of December, which told the node its voxels and its drones. An independent review of the changed code found no crash, no race and no difference from the map builder's counting; the edge cases that it found were repaired before these runs.
- **The map builder:** a replay made of `mapping_util`'s own code. It gives a drone's own maps of that flight in 99.1 % of the voxels, and the maps of the real program, run beside the real node on a desktop computer, in 99.65 %.
- **Tests without a camera** (`-DBUILD_MAP_CLOUD_TEST=ON`): `map_cloud_test` (564 checks: made-up clouds against a model of the map builder's counting, also with readings exactly on the faces of the voxels), `pose_store_test` (38: the pose between two poses, carried on, another
  drone's place, and what tf2 does with odd poses), `tracked_drones_test` (14, and 4,800 random decisions against the map builder's own code). They pass on the desktop and on the Orin.
- **On the Orin** the package builds and the node runs at its pace with the poses of five made-up drones ([what it costs](map_cloud.md#what-it-costs)). The recordings were not played there.
- **Not tested:** flight; six drones; drones and the box or plate in one recording; `f9` and `f8` with the map builder of December beyond the one row for `f8`; a map builder with other settings than the fleet's.

## Several drones among obstacles (simulation)

Five and six drones roaming among two boxes and two plates, with the fleet's planner and map builder of December built on a desktop computer: with an ideal sensor, in a closed loop through the real map builder and this package's cloud rule and `map_cloud` stage (true ranges), and the network alone on such a scene drawn into
real pictures. One run of 5 to 10 minutes per case. Results and what was not tested: [fleet_flight.md](fleet_flight.md#five-drones-among-two-boxes-and-two-plates-a-simulation).

## f8 and f7: the clouds of the version before

`f9` was added beside the networks of the version of 2026-12-21 (commit 10f0a23). Tested on a desktop computer, the first row on the Orin:

| Test | Result |
|---|---|
| **On the Orin**: the released node and this one, both with their launch files, 30 sets per second, rendered pictures: nothing named (that was `f8` then), `network:=f8`, `network:=f7`, `columns:=1`, `depth_mode:=refine4`, `depth_mode:=f7` | the same clouds, byte for byte, and the same rate: 14.8 clouds per second with the default (25.7 with `f7`). They are 3 to 8 ms younger: 87 instead of 93 ms |
| `f8` with the default settings, with `columns:=1` and in mode `f7`; `f7`; `refine4`: the released version against this one, 40 sets each of two flights and of the box recording | the clouds are the same, byte for byte (18 of 18 comparisons) |
| The node with its launch file: nothing named, `network:=f8`, `network:=f7`, 39 different sets | the same clouds, byte for byte. One thing differs on purpose: the node now finds the [lens terms](calibration_and_masks.md) beside the calibration file by itself. For the test both were given the same file |
| `network:=f9`, as an argument and in the drone's settings file, against the state before the networks could be chosen | the same clouds, byte for byte: the tests of this page hold for it |
| Which settings follow from the network: both launch files, 33 ways to name it, right and wrong ones | as written in [parameters.md](parameters.md); a name that does not exist stops the node with a message |
| `scripts/download_models.py` and `scripts/build_engine.py` with `f9` | on the Orin the shipped engines are installed in 3 s, and a build of the engine takes half a minute with the measurements of an earlier one; on a desktop the engine is built and works |
| The calibration alarm with each of the networks: the drone's own file, and that of another drone | the good line with its own after 11 to 12 s; never with the other one |

## Faults that were put in on purpose

| Test | Result |
|---|---|
| 27 faults of files and settings: engine or kernels missing, cut off, of another version, one bit changed; settings that exclude each other | the log names the reason; `f8` takes over, or the node stops; no crash |
| 23 faults in the calculation: colours exchanged, cameras exchanged behind the calibration, mask left out, samples half a pixel off ... | the self-test at the start finds all 23 (mode `f7`: 21) |
| A calibration with impossible numbers | the node stops and names the camera |
| **A calibration in which two of the four camera distances are 1.6 times too long** (30 sets) | these two pairs measure everything 1.6 times too far, with trust, and the calibration alarm says "fits". Only the comparison at the start notices it: `THE CALIBRATION FILE MAY BE WRONG` |
| **Two camera topics exchanged** (four drones, all six ways) | nothing stops the node, and with neighbours exchanged 28 % of the pixels are trusted all the same. But the line `The calibration file fits the cameras` never came (0 of 48 tests), and after 30 seconds the node says that it could not check the file |
| Black, white, grey, noise, stripes, all four pictures the same, upside down | no number that is not finite; no texture: no trusted pixel; the same picture four times or upside down: 2 to 4 % trusted, nearly all nearer than 1 m |
| The calibration alarm with recorded flights of four drones | outdated file: warning in 48 of 50 flights, about 14 s after the start; right file: no warning in 61 minutes; one camera turned sideways by 0.4 degrees (by calculation): seen in 97 % of the looks. A second count with other pictures: the same 48 of 50; right file: the good line in 37 of 37 tests, no warning in 65 minutes |
| **The calibration file of another drone** (12 pairs of drones, and the example file 4 times) | never the good line. After 30 seconds the node says that it could not check the file, and names this as one of four possible causes |
| **One camera tilted or rolled by 4 to 15 degrees** (16 tests) | its two pairs find nothing in common, the two others fit. In the node (6 degrees): `ONLY PARTLY CHECKED ...` after 10 to 14 seconds, and `A CAMERA PAIR MEASURES NEXT TO NOTHING` for its two pairs. By 0.5 to 3 degrees: the warning in 24 of 24 tests |

## Test it yourself

```bash
ros2 run depth_estimation_ros2 fake_cameras c0.jpg c1.jpg c2.jpg c3.jpg --rate 30       # four pictures of your drone, again and again
ros2 topic hz /depth/pointcloud/combined
```

[tools.md](tools.md) shows how to look at the cloud of one situation, how to measure the time per set, and how to check an obstacle.
