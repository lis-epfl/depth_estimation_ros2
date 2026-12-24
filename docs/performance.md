# How fast, how accurate

All times: Jetson Orin NX 16 GB, JetPack 6.2.1, TensorRT 10.3, GPU clock at 612 MHz (the setting of the fleet), four JPEG pictures of 1280 x 800. Where no network is named, the numbers are for `f9` ([which version](../README.md#which-version-f10-f9-f8-or-f7)).
"`f8`" always means the default settings of the version of 2026-12-21.

## Speed

| | **`f9`** | `f8` (the default until 2026-12-24) | `f8` with `columns:=1`; `f7` | `depth_mode:=refine4` |
|---|---|---|---|---|
| GPU time per set | **23.9 ms** | 66.8 ms | 38.4 ms | 43.1 ms |
| clouds per second the node can do | **30** (cameras at 30 per second) | 15 | 25 | 24 |

`depth_mode:=f7` (without the refinement stage) takes 1.5 ms less with `f9` and 2.0 ms less with the others. At 918 MHz, the highest clock of the GPU (setting it needs root), `refine4` takes 29.8 ms.

**With `f9` the node gives a cloud for every set of the cameras while a cured map builder keeps up** (`max_rate_auto`), otherwise 15 per second (`max_rate`). On the Orin NX the fleet's map builder of April kept up with 30 clouds per second when no other program kept the
processor busy ([map_builder.md](map_builder.md#it-must-be-faster-than-the-clouds)). Sets that are not used
are left out before anything is computed.

### The age of a cloud

| From the arrival of the pictures to the cloud at its reader | average | 95 % below |
|---|---|---|
| `f9` | **33 ms** | 34 ms |
| `f8` | about 100 ms | |

Measured with the default settings of `f9`, 30 sets per second and pictures of 255 KB; the longest of 180 clouds took 2 ms more than the average. With `max_rate:=0`, 30 clouds per second: the same. Pictures of 120 KB, as the drones send them: 1 ms less. Four other programs that keep a processor core busy each: 4 ms more. Without
`fast_decode`: 6 ms more. Without `fast_decode` and `large_messages`: 9 ms more. The first cloud after a start: 10 to 20 ms more. With the picture times of two real flights and every set used,
a cloud was at its reader 37 ms after the fourth picture (95 %: 44 ms; network before its last training).

**On the drone add about 50 ms.** The time stamp is the moment of the exposure. In recorded flights the pictures reached the computer 49 ms after it (95 %: 61 to 66 ms). So a cloud is about 82 ms old when it is
published, and `ros2 topic delay` shows about 0.08 s. The newest cloud that a reader has at any moment is older, because the next one is still to come: on average about 99 ms with 30 clouds per second and 115 ms with 15 (calculated).

With the map builder at work beside the node, from the time stamp to the sent cloud on the bench: 32 ms at 15 clouds per second, 33 ms at 30 (longest: 39 ms, and 44 ms in the first 3 seconds after a start). Beside 2, 4, 6 and 8 busy programs: 35, 45, 48 and 45 ms.

**An older camera driver** puts the time of sending into the stamps instead of the time of the exposure. With recordings of such a driver the limit of 15 gave 12.5 to 14.9 clouds per second, with gaps up to 0.18 s. The driver of the
latest flights stamps the exposure and gives an even 15.

### Load

The node needs 51 % of one processor core at 15 clouds per second and 96 % at 30, the map builder beside it 94 % and 190 %; the whole computer has 800 %. The node needs about 370 MB of memory. Power of the whole computer module with both programs: 11.6 W at 15 clouds
per second, 16.3 W at 30 (the node alone 10.8 and 14.3 W; with `f8` 17.3 W; without the node 7.1 W). On the bench the Orin stayed at 78 °C and its GPU at 612 MHz. Inside a drone that was not measured.
Building and sending a cloud takes 4 ms.

### What 30 clouds per second cost the other programs

Node and map builder together on the Orin, beside small test programs that work like other programs of a drone (not the real ones). Time from the planned start of a piece of work to its end: average, 99 % below, longest.

| Test program | beside both, 15 clouds/s | beside both, 30 clouds/s |
|---|---|---|
| 3 ms of work every 10 ms, real-time priority (as `swarm-nxt` starts its controllers) | 2.98, 3.02, 3.04 ms | 3.00, 3.06, 3.18 ms |
| the same with normal priority | 3.35, 7.7, 9.0 ms | 3.56, 8.3, 9.1 ms |
| 25 ms of work every 50 ms, normal priority (like a planner) | 25.1, 29.2, 30.5 ms | 26.0, 30.9, 32.1 ms |
| 3 ms of work for the GPU every 33 ms (like an odometry) | 4.4, 7.8, 8.1 ms (alone 3.0) | 5.6, 7.9, 8.2 ms; the clouds come 4 ms later |
| 7 ms of work for the GPU every 33 ms | 10.5, 17.7, 18.0 ms (alone 7.3) | the node stays at 15 by itself, because the network then needs 32 ms per set |

**The fleet's recorder takes every cloud** (`drone_rosbag_topics` has `/depth/*`): 2.6 GB per minute at 15 clouds per second as before, 5 GB at 30. Beside node and map builder on the Orin it needs a third of a processor core, and nothing was lost: 627 of 627 clouds gave a map, and the newest map was as old as without the recorder (76 and 75 ms). It recorded into the memory there; whether the disk of a drone keeps up was not tested. Look at the free space before the flight (`df -h`), or take `/depth/*` out of the list.

## Shared memory

Clouds travel to the map builder through shared memory. ROS 2 (Fast DDS) reserves 512 KB for it, but a cloud has about 3 MB. What finds no room is sent again 10 ms later. With other programs on the
processor, 28 % of the clouds came late in this way (435 of 1564). With `f9` the launch file therefore gives the node 16 MB (`large_messages`, `config/fastdds_large_messages.xml`): 0 of 1570 late.

- It has no effect with `ROS_LOCALHOST_ONLY=1`, and a profile named in `FASTRTPS_DEFAULT_PROFILES_FILE` is kept.
- If `/dev/shm` has less than about 20 MB free, Fast DDS writes `Unable to Register SHM Transport`. All clouds still arrive, a few milliseconds later.
- Use `large_messages` and `fast_decode` together or not at all: `fast_decode` alone sends the clouds while the next pictures arrive.

## fast_decode

A picture is decoded the moment it arrives, not when the set is complete, by a JPEG decoder of the package, and only in the blocks the network looks at (about half of the picture). The clouds are the same bit for
bit. Pictures the decoder does not know, and damaged ones, go to OpenCV as before.

For developers: outside those blocks the picture buffers hold **old** pixels. Code that looks at whole pictures must ask `F7Pipeline::ReadBlocks()`, or set `fast_decode: false`.

## Accuracy

Real recordings that no training and no choice of settings had seen: 531 picture pairs from 21 recordings in 16 places, with measured distances (laser, depth cameras). Trusted = trust of 0.7 or more. The network alone: without the refinement stage and the cloud
rule. These are other cameras than the drone's; the distances are converted to the 15 cm between the drone's cameras. Hardly any wires or thin posts are in them.

| Pixels | trusted, `f8` → `f9` | of these more than 10 % too far | of these off by more than 10 % |
|---|---|---|---|
| nearer than 4 m | 87.1 → 88.8 % | 2.7 → 2.1 % | 4.3 → 3.8 % |
| near objects in front of something farther, nearer than 4 m | 73.3 → 82.4 % | 7.7 → 5.6 % | |
| 8 to 12 m | 92.9 → 91.9 % | | 17.1 → 16.2 % |
| 12 to 20 m | 91.4 → 89.8 % | | 30.3 → 30.0 % |

The measured distances themselves have errors at the edges of objects: the pictures contradict the laser at about 45 % of the near places that count as "too far". So read the differences, not the absolute values.

Points in free space: 0.16 % of the trusted pixels nearer than 4 m stand at less than two thirds of the true distance (`f8` 0.13 %).

## The finished cloud near the drone

Share of the directions to a surface nearer than 4 m that stay **open**: the cloud holds no point there, or one clearly behind the surface (more than 10 % and 0.2 m). A map builder clears such a direction.

| Pictures | `f8` | `f9` |
|---|---|---|
| recorded flights of the fleet (distances from a large stereo network, not measured) | 2.6 % | 1.5 % |
| the same with near obstacles copied in | 12.5 % | 1.6 % |
| the same with narrow columns copied in | 4.3 % | 2.1 % |
| the same with wires copied in | 37.1 % | 13.3 % |
| 12 public recordings, distances measured with a laser | 8.7 % | 7.5 % |
| plain rendered rooms | 24.7 % | 12.3 % |

**In the recorded flights nearly all of the gain is with the drone standing on the floor** (8.4 → 3.3 %). In the air little was open before (1.5 → 1.2 %; other flights of the fleet 1.3 → 1.1 %). There the gain is with things that stand near and narrow in front of a far background: obstacles copied in
10 → 0.4 %, wires copied in 37 → 14 % (only sets in the air). On the 531 picture pairs that nobody had used before, with measured distances and other cameras: 5.8 → 3.3 %.

Most of the gain comes from the [cloud rule](how_it_works.md#the-cloud-rule); with wires and in plain rooms the network adds to it. One half of these pictures was also used to choose the limits of the rule; on the other half the gain is as large. What stays open:
[limits.md](limits.md).

### What the map builder gets

The same question, asked the way the map builder works: voxels of 0.2 m, one point stops a ray. Share of the rays to a real surface nearer than 4 m that **go through it** and end more than 0.45 m behind it (counted with a second, independent program, ten random positions of the voxels for each set; distances in the flights from a large stereo network):

| Pictures | `f8` | `f9` with the older cloud rule (`own_reading_rule: false`) | `f9` |
|---|---|---|---|
| flights of the fleet, in the air | 1.3 % | 1.3 % | 1.3 % |
| flights of the fleet, on the floor | 4.9 % | 9.6 % | **2.7 %** |
| other flights of the fleet, in the air | 1.0 % | 0.9 % | 0.9 % |
| other flights of the fleet, on the floor | 6.4 % | 11.4 % | **3.5 %** |
| rendered scenes | 7.4 % | 3.4 % | **2.5 %** |
| rendered scenes with wires | 13.1 % | 7.6 % | **4.0 %** |
| plain rendered rooms | 7.0 % | 6.6 % | **1.4 %** |
| rendered rooms with blank walls | 6.8 % | 10.2 % | **0.9 %** |

So with the drone on the floor and in rooms with blank walls `f9` with the older rule would open more of the map than `f8`; there it needs its own rule. In the air recorded flights show no difference here.

**The size of the voxels** in the map builder of the drones may be another one ([map_builder.md](map_builder.md)). The rule was therefore tried with other sizes. Rays that go through a real surface, `f8` → `f9`
(a second program, which counts a little less in all groups):

| Voxels of | flights, in the air | flights, on the floor | rendered scenes | with wires | plain rooms | rooms with blank walls |
|---|---|---|---|---|---|---|
| 0.1 m | 0.65 → 0.57 % | 1.9 → 1.6 % | 7.1 → 4.2 % | 8.9 → 4.5 % | 18 → 5.7 % | 20 → 7.8 % |
| 0.3 m | 1.7 → 1.7 % | 1.2 → 0.9 % | 6.1 → 2.9 % | 8.6 → 3.6 % | 13 → 2.3 % | 11 → 1.6 % |

**The price:** a little less free space. 9.9 instead of 8.6 % of the rays in the flights end more than 0.45 m in front of the surface (in the air 7.1 instead of 5.6 %; other flights: 17.4 instead of 16.4 %), 12.4 instead of 8.0 % in scenes with wires, 22.6 instead of 15.7 % in rooms with blank walls (`f9` instead of `f8`). In rooms where half of the walls are blank, the stop points alone let the free space end more than 0.3 m before a near surface in 41 instead of 24 % of the directions: the drone may see its way
as blocked there, although it is free. In such rooms the rule also marks
more voxels as obstacles where nothing is: about 70 instead of 29 per cloud (same network, older rule). In flights it is 7 instead of 8, with wires 19 instead of 27.

## Brightness

Share of the pixels nearer than 4 m that are trusted, pictures made brighter or darker by calculation (measured with the network before its last training, not repeated):

| Brightness | 2 x | normal | 1/10 | 1/50 |
|---|---|---|---|---|
| `f9` | 59 % | 98 % | 97 % | 76 % |
| `f8` | 78 % | 96 % | 97 % | 89 % |

Pictures that are too bright are the weak side: keep the exposure from getting brighter. Beyond 4 m `f9` is somewhat worse than `f8` in some noisy, dark or blurred pictures.

## Against another network

Network `f7` at `columns` 1 and S2M2, a large public stereo network, on synthetic scenes; share of pixels off by more than 10 %:

| | TartanAir | UnrealMVS | OmniHouse | lens of the fleet |
|---|---|---|---|---|
| F7 with refinement | 3.97 % | 2.55 % | 1.12 % | 0.74 % |
| F7 | 4.47 % | 2.73 % | 1.10 % | 0.77 % |
| S2M2-S | 5.23 % | 1.82 % | 2.65 % | 1.53 % |
| S2M2-M | 4.40 % | 1.86 % | 2.65 % | 3.99 % |

On the Orin S2M2-S needs about 1 s for a set and S2M2-M about 2 s.
