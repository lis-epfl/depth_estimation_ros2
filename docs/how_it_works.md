# How it works

This page describes the node with network `f9` ([which version](../README.md#which-version-f10-f9-f8-or-f7)). What is different with `f10` stands on [its own page](f10.md). What `f8` and `f7` do otherwise: they run on standard TensorRT engines without own kernels, their [cloud rule](#the-cloud-rule) is simpler, and they do not
notice a [covered camera](#a-covered-or-black-camera).

```
4 fisheye pictures (JPEG) ─► decode, only where the network looks             CPU, while the pictures arrive
                          ─► sample the pictures on the grid of the network   GPU, own kernels
                          ─► network, 4 pairs of neighbouring cameras         GPU, TensorRT with own kernels, 8-bit numbers
                          ─► refinement stage (mode refine)                   GPU
                          ─► merge into one window per camera                 GPU: distance and trust per pixel
                          ─► cloud rule: which pixel gives which point        CPU, 2 to 3 ms
                          ─► /depth/pointcloud/combined
```

1. **Four pairs.** Every two neighbouring cameras (about 90 degrees apart, 15 cm between the lenses) form a stereo pair: front, left, back, right. Each pair looks at a window of
   116 degrees along the horizon. A direction is measured only if both cameras of a pair see it.
2. **The network** compares the two pictures of a pair along the line that joins the cameras and finds the shift of every pixel. A small shift means far away: at 10 m
   it is about 2 pixels. For every pixel it also gives a **trust** from 0 to 1. Trust is low at the edges of near objects, on surfaces without texture and in over-exposed areas.
3. **Merge.** The four pairs, each with the left and the right camera as reference, give eight results. They are merged into four windows of 264 x 264 pixels, 120 x 120
   degrees each, centred 8 degrees above the horizon. The view is fixed to the drone: it tilts with it.
4. **The cloud rule** decides for each pixel whether it gives a measured point, a safe point, a stop point or none.

The network is "F7", a small stereo network for this camera arrangement, trained on synthetic scenes with exact truth and on real fisheye pictures. Its weights are `f8` or, newer, `f9` (the default network, `f10`, is built differently: [its page](f10.md)), both at twice the column rate ([networks](#networks-and-columns)).

## The second look

An option for places with cables, wires or rails, switched off by default. With `second_look: true` in the drone's settings file the network gets a fifth picture pair per set: the upper or lower half
of one pair's picture with twice as many rows, there where the set before showed the most thin things near the drone. Its trusted readings are added where the first look has none or a much farther one.

- **What it brings.** Tested with wires drawn into pictures of two real flights, nearer than 4 m, in a second, independent count †. Drone in the air (18 sets): 13.4 instead of 20.8 % of the directions to the wire are open. But nearly half of this gain is
  one picture, in which the option put a false obstacle in front of the wire; without that picture it is 9.1 instead of 13.8 %. On 36 rendered sets: 17.3 instead of 20.3 %. On a flight without wires the map did not change.
- **Where it brings next to nothing:** with the drone on the floor (13.4 instead of 14.3 %), at level wires, in noisy pictures, and while a camera is covered (it then looks at that camera's pictures).
- **What it costs:** 7.3 ms more GPU time per set (31.1 instead of 23.9 ms, measured on the Orin NX): enough for 25 sets per second, not for 33. Also 0 to 7 % more false single points, and an engine of its own. `scripts/download_models.py` installs it. If the package holds none for your computer,
  `python3 scripts/build_engine.py --network f9 --second-look` builds one; the first build takes half an hour and more on an Orin NX.

It works with `f9` only, and looks at one place per set, not everywhere. The node says `SECOND LOOK: on`. Without its engine it says `THE SECOND LOOK CANNOT RUN` and flies without it.
**It was never tested with a real wire, and it has not flown.** Do not rely on it near wires. († = measured with the network before its last training.)

## The cloud rule

The map builder clears every direction that holds no point. So the node must not leave out a direction just because it is unsure. It must not invent obstacles
either. The rule of `f9` (`include/depth_estimation_ros2/own_or_fill.hpp`; parameters `safe_cloud`, `own_reading_rule`) works in this order:

- **Measured point.** A reading is used when its trust is high enough. How high depends on the surroundings: 0.7 (`trust_min`) where no nearer surface is around. Within 2 pixels of
  a surface that is clearly nearer (1.15 times), 0.95, because there the reading is often a look *through* the edge. Farther from the edge less is enough: 5 to 8 pixels away 0.45, or any trust
  if the surroundings say the same.
- **Safe point.** A pixel whose own reading is not good enough gets the distance of the nearest trusted surface within 8 pixels (3.6 degrees), continued along its slope. Towards the drone a surface is
  continued only where it is straight, so that a small body such as another drone does not get points in front of it.
- **Stop point.** Where neither exists, an uncertain reading nearer than 4 m still gives a point, from trust 0.1 on, at 0.8 of the distance read. A stop point also stands in front of a pixel's point wherever a
  nearer surface may reach to this pixel. One point in a voxel stops the ray of the map builder; ten mark an obstacle. Stop points are thinned to one per 0.1 m: so they keep the map from being cleared and seldom mark an obstacle by themselves (in flights about 1 voxel per cloud, in rooms with blank walls 10).
- **Nearer than 0.3 m** (`range_min`): the point stands at 0.3 m. Before, such an obstacle vanished from the cloud.
- **No point**: no trusted surface near by and no usable reading: sky, far background, the middle of large blank areas.

**With `f8` and `f7`** the older rule of 2026-12-21 works (`own_reading_rule: false`): from trust 0.7 on a pixel gives its own reading, below that the safe point, and nothing where there is none. There are no stop points.

What it brings. Share of the directions to a near surface that the cloud leaves open (no point, or one clearly behind the surface), 270 sets of the fleet's flights:

| Distance | `f9` with its rule | `f9` with `own_reading_rule: false` | `f8` |
|---|---|---|---|
| 0.3 to 0.6 m | 1.7 % | 20 % | 8.5 % |
| 0.6 to 1.0 m | 1.5 % | 8.6 % | 4.8 % |
| 1.0 to 1.5 m | 1.7 % | 4.1 % | 2.8 % |
| 1.5 to 2.0 m | 0.7 % | 1.0 % | 1.0 % |
| 2.0 to 4.0 m | 1.6 % | 1.8 % | 1.9 % |

Nearly all of this difference comes from the sets in which the drone stands on the floor. In the air surfaces nearer than 1 m were hardly ever open in recorded flights, with or without the rule. There the rule keeps near obstacles from vanishing: obstacles drawn into the pictures were open in
13 % of their directions without it and in 0.4 % with it (`f8`: 10 %).

**The rule must stay on with `f9`: its limits were set for this network.** With the older rule `f9` leaves more open than `f8` on
the floor close to a standing drone (table above) and on plain things (obstacles drawn into all flights 15.7 instead of 12.5 %; with the rule 1.6 %), and less with drawn columns (3.5 instead of 4.3 %) and drawn wires (21 instead of 37 %).
This is not because the network sees less in general. With `safe_cloud:=false` for both, `f9` leaves fewer directions open than `f8` in 20 of 24 sets of pictures (flights 6.5 instead of 8.2 %), about as many in two, and more in two: rendered rooms with
blank walls (43 instead of 40 %) and a rendered house (24 instead of 21 %). But its doubt lies in larger patches, which the older safe points do not reach.
With `f8` the new rule was not tested enough to be its default.

The rule does not make every single direction safer than the older one (`own_reading_rule: false`). Some rays of the map builder slip through between the thinned stop points: of the rays that end inside 4 m with the older rule, 0.3 to
0.6 % in flights end more than 0.3 m farther away or nowhere, up to 1.9 % in rooms with blank walls and with wires (network before its last training). In sum far fewer rays go through a real surface ([numbers](performance.md#what-the-map-builder-gets)).

What it cannot do: a wrong reading that the network trusts, with no nearer surface beside it, stays in the cloud. See [limits.md](limits.md).

## A covered or black camera

(The numbers of this section were measured with the network before its last training.)

A covered lens gives a picture without any contrast. The network answers all the same, with uncertain readings close to the drone; as points they would wall the drone in. So the node looks at
every picture: if its brightest and darkest places (2 % left out at both ends) differ by less than 10 of 255 levels, the picture *shows nothing*. While that is so

- the readings of the two pairs that use this camera are left out (up to 77 degrees from its axis; from 77 to 95 degrees only trusted readings beyond 1 m stay);
- that side gets single **keep points** 0.45 m and 0.65 m from the camera. They stop the rays of the map builder, so what the map knew on that side stays. They mark no obstacle;
- the log says `A PICTURE THAT SHOWS NOTHING (cam..)` every 2 seconds.

In replays of flights with one covered camera the drone's own place was blocked in 98 % of the moments without this cure, and in 13 % with it, as often as with no camera covered. The
blind side is still marked free in 26 % of its places (83 % without the cure): **the drone must not move towards that side.** In 18 recordings the
lowest contrast after the first two seconds was 100 levels, so a false alarm in normal flight is unlikely. The first pictures after the cameras start are often white, black or grey and
do trigger it.

`covered_camera_voxel` must be the voxel size of the map builder. The check needs `gpu_preprocessing: true`. It is on with `f9`; with `f8` and `f7` the parameter is 0.0 (off).

**A fogged lens** keeps its contrast. The node finds it by the answer of the network: if a camera pair trusts less than 10 % of its pixels (in 2,415 sets of normal flight with this network never less than 52 %, behind a fogged lens at most 5 %), the uncertain
readings nearer than 1 m and the trusted ones nearer than 0.7 m are left out on that side, keep points take their place, and the log says `A CAMERA PAIR MEASURES NEXT TO NOTHING`. Everything farther away stays: the cause can also
be a blank wall. What this does in replays (15 pieces of flight, the pictures of one camera blurred):

| | clear lenses | one fogged lens, without this step | one fogged lens, with it |
|---|---|---|---|
| the drone's own place is not free | 13 % of the moments | 29 % | 19 % |
| places of obstacles on that side marked free | 0.3 % | 31 % | 15 % |
| false obstacle voxels at a moment | 1.5 | 11 | **37** |

So the map stays safer, but that side fills with false obstacles until the lens is clean.

**A lens that is covered in part is not noticed**: neither test is made for it, and no message comes. Tried with one half of a picture black (12 other pieces of flight, a second program): with a sharp edge the drone's own place was not free in
40 to 43 % of the moments (with the older cloud rule 10 %), with a soft edge, as something close to a lens gives, in 2 to 4 %. Water drops and dirt were not tested.

## Depth modes

| `depth_mode` | What runs | GPU time per set, Orin NX at 612 MHz | Use |
|---|---|---|---|
| `f7` | the network alone | about 1.5 ms less than `refine` | when every millisecond counts |
| `refine` (default) | network + refinement stage | `f9` 23.9 ms, `f8` 66.8 ms | the drone |
| `refine4` | network at the standard column rate + a more careful refinement | 43.1 ms: 24 clouds per second (29.8 ms at 918 MHz) | most accurate range, for recordings; not with `f9` |

Details of the stage: [refinement.md](refinement.md).

## Networks and columns

- **`f9`** is `f8` trained further, on the same data and on rendered scenes with blank walls, level bars and wires, with zeros in 26 layers and the 8-bit rounding in the loop. It has an [engine of its own](engines.md#the-fast-engine-network-f9).
- **`f8`** (the default until 2026-12-24) was trained on synthetic scenes and on real fisheye pictures. **`f7`** saw only synthetic scenes; it measures the wall *behind* a white box in a white hall with full trust. Use `f7` only to repeat
  old results.
- **Columns.** The network works on cells of 8 pixels. At `columns: 2.0` a cell is 0.9 degrees wide instead of 1.8. A flat object in the tone of its background needs about three cells to be measured. This is why
  2 is the default. It adds no detail from the cameras (they resolve 4.4 pixels per degree); it makes the network look closer. `f7` and `refine4` have no form for 2.

What `f8` and the finer columns were made for: a flight past a tall box painted in bands, white on white. None of these pictures was used in training.

| 117 sets, 3.3 m and 2.3 m from the box | `f7` | `f8`, columns 1 | `f8`, columns 2 | `f8` with the safe cloud (its default), and `f9` |
|---|---|---|---|---|
| sets in which a ray of the map builder gets through the box | 53 | 18 | 2 | 0 |
| the box's white top: measured right with trust / behind the box with trust | 14 / 51 % | 24 / 9.4 % | 98 / 0.7 % | as columns 2 |

(The first three columns without the safe cloud.)
