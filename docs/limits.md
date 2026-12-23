# What the system cannot see

Four cameras in one level plane, about 15 cm apart, look for the same thing in two pictures. What looks the same after a shift, has no texture or shows
a mirrored room is measured wrongly or not at all. This page says how often, and what helps.

**Open** means: in this direction the finished cloud holds no point, or a point behind the object. A map builder clears such a direction. All shares are for
distances up to 4 m. All numbers are for network `f9` ([which version](../README.md#which-version-f9-f8-or-f7)), unless `f8`, the default, is named. Rows without a mark: its final weights. Rows with † were measured with `f9` before its last training, and not repeated.

## Level bars and cables

Stereo measures the shift between two cameras along the line that joins them. A bar that runs along this line looks the same after every shift. In front, behind and
on both sides of the drone these lines run across and along its heading, and all four lie in one level plane.

| Bar or cable | Open |
|---|---|
| level bar, parallel to the line between the two cameras | 36 % |
| the same bar turned by 10 degrees | 4 % |
| upright bar | 1 % |
| level bar 2 cm thick, parallel | 69 % |
| level bar or cable, 2 to 8 cm thick, **at the height of the cameras**: heading 0 / 20 / 45 degrees | 30 / 34 / 37 % |

The same for whole objects of a kind that no training has seen (open share of their level parts, 1 to 3.5 m away), by the angle between the object and the drone's heading:

| Level object | 15 degrees above or below the cameras: 0 / 15 / 30 / 45 degrees | at the height of the cameras: 0 / 15 / 30 / 45 degrees |
|---|---|---|
| cable, 2 cm | 54 / 14 / 5 / 4 % | 65 / 66 / 62 / 62 % |
| beam, 10 cm | 11 / 5 / 2 / 3 % | 27 / 28 / 29 / 30 % |
| beam, 20 cm | 17 / 2 / 1 / 1 % | 18 / 11 / 11 / 8 % |
| railing | 43 / 33 / 19 / 16 % | 41 / 34 / 28 / 24 % |
| shelf boards | 19 / 6 / 8 / 6 % | 25 / 9 / 6 / 7 % |
| table top | 10 / 3 / 4 / 1 % | 48 / 45 / 42 / 32 % |

On average over the six, at another height than the cameras: 26 % in line with the object, 6 % turned by 30 degrees.
The heading counts in steps of 90 degrees: along and across are equally bad. `f8` is worse (cable 97 %, beams 67 %, railing 77 %, shelf 51 %, table 39 % at 15 degrees above or below the cameras and
heading 0).

What helps:

- **A tilt of 5 to 10 degrees** (rolling or pitching) shows the bar. With the tilts of recorded flights the share of open level bars is 39 to 45 % while hovering and 13 to 17 % at more than 1 m/s (computed †). So hovering and
  the slow approach are the dangerous moments.
- **The nose turned by about 30 degrees (20 to 45) away from the direction of the walls.** This helps for everything that is not at the height of the cameras. In a room most level things run along the walls, so
  a heading in line with the walls is the worst one, and in three recorded flights the fleet had it 99 % of the time. Walls are covered as well as before; only a completely blank wall 1 to 2 m away can get a few points worse †.
  **It cannot be set today:** `swarm-nxt` commands heading 0, whatever the planner sends. One value has to be changed there: `yawToQuaternion(0.0)` in
  `ros_packages/omninxt_bridge_ros2/src/trajectory_converter_node.cpp`, in radians against the x axis of the room's frame (`0.52` = 30 degrees). Not flown yet: try it first in an empty room.
- **Climbing and sinking slowly by 20 to 30 cm** in front of a place where cables may hang takes them out of the height of the cameras.
- **The option `second_look`** ([numbers](how_it_works.md#the-second-look)) closes some of the gaps at single slanted wires. For level bars and cables it does little. Off by default, and never tried with a real wire.
- Cables, table edges, shelves, barriers and window sills at flying height: **remove them or stay away from them.** They cannot be marked by hand: with the depth on, the fleet's map builder (April) reads nothing but the clouds.
- Mounting neighbouring cameras 1.3 cm apart in height (5 degrees) would cure it at the root (simulated: 64 → 10 % open) †. Not built.

The cloud rule only keeps such a direction from being cleared. A level bar is rarely *marked* as an obstacle: at 18 % of its places. The last training showed the network such bars. **It does not see them now; it doubts there**, so the map is not
cleared. The price: a false obstacle often stands a little in front of the bar (at 41 % of the bars; `f8` 13 %).

## Fences and grids

| Upright bars, 1.2 m from the drone, gap between them | 8 cm | 12 cm | 20 cm | 35 cm |
|---|---|---|---|---|
| open | 85 % | 49 % | 5 % | 2 % |

All four widths together: 44 %.

A fence whose bars stand closer together than the two cameras (15 cm) is hardly visible: a match with the next bar gives a possible distance as well,
behind the fence. In the map, after the safety margin of 0.4 m around every obstacle, 1.2 m in front of the fence 53 % of its area is still free with gaps of 8 cm, 27 % with 12 cm, 2 % with 20 cm; a wire mesh of
8 cm: 21 %. Irregular bars are nearly as bad. Flying nearer does not help. Stay away from fences, nets and railings.

## Mirrors, screens, glass

| Surface (38 indoor scenes with measured truth †) | Pixels that are trusted and lie behind the surface |
|---|---|
| dull surface | 0.1 % |
| switched-off TV screen | 59 to 80 % |
| glossy fridge front / mirror / glass door of a washing machine | 61 / 53 / 46 % |
| clear bottles, oven and microwave doors | 0 to 1 % |

The node measures the mirrored room, correctly and with full trust. No setting helps. Cover such surfaces or keep away. Window panes were not tested; what is
behind clear glass will be measured, not the glass.

## Surfaces without texture, light

- **Blank, evenly lit walls and ceilings** give few points. An uncertain wall is not cleared, but it may never be marked either. A perfectly blank ceiling can look like
  an overcast sky and be read as infinitely far, with trust: no point there. In 18 rendered rooms made to provoke this, 1.0 % of the ceiling's pixels nearer than 4 m
  were read so (`f8`: 38 %).
  The other way round, an even sky above a courtyard can be read as a ceiling: a false obstacle above the drone. In rendered courtyards that happened to a quarter of the sky, with full trust to 8 %. The open sky
  outdoors was read rightly.
- **Too bright is much worse than too dark.** With pictures 1.5 times brighter the share of trusted pixels inside 4 m falls by 16 points; at half the brightness by 1 point †.
  The cameras are set bright already (reserve only 1.25 times). Never make the exposure brighter; darker costs nothing.
- **Very dark:** down to one eighth of the normal brightness almost nothing changes (92 → 90 % trusted), at a twenty-fourth 53 % †. A picture without any scene in it is
  reported as `A PICTURE THAT SHOWS NOTHING`.
- **One camera twice as bright as the others, or all of them nearly dark** (3 % of the normal brightness): near objects are open in 8 % of their directions, with even light in 1.6 % (`f8`: 27, 34 and 12 %). The gain is the cloud rule's:
  `f8` with the same rule would leave only about 4 % open here.
- **A smeared or fogged lens** leaves almost no trusted pixels on its side (0.2 %) and uncertain points close to the drone †. With `f9` the node recognises it, leaves the false points out and reports it; the drone is nearly blind on that side ([more](how_it_works.md#a-covered-or-black-camera)). **A lens that is covered in part gives no message.** Clean the lenses.

## Small, narrow, near, far

- **Narrow objects in the tone of their background** need about 2.7 degrees of width (three cells of the network) to be *measured*: 14 cm at 3 m. Narrower ones are
  often kept in the map by safe points.
- **Another drone** of the fleet's size that does not send its position is missing in 1 of 200 clouds up to 3.4 m, in 4 of 100 at 3.4 to 4 m, in 16 of 100 at 4 to 5 m,
  and beyond 5 m in more than a third †. In dark surroundings it is worse. **In the map it is safe even less often**: with the fleet's map builder its place inside 4 m was called free in 11 % of the moments with 30 clouds per second and in 23 % with 15 (replay of two recorded
  flights in one hall), and in 70 % when it flew faster than 2 m/s (15 per second †). So every drone in the air must send its position.
- **People** showed no special fault †.
- **The lamps of a motion-capture hall** flash: on in one picture, off in the other. Such a spot high on a wall can become a small false obstacle 2.5 to 4 m away. The network was trained against it: drawn flashes were trusted as something near in
  0.6 % of the cases instead of 6 %, lamps with a wide glow in 11 instead of 23 %. A real small thing that flashes is missed in nearly half of the cases, with and without this training †.
- **Nearer than 0.3 m:** the point stands at 0.3 m, whatever the true distance is.
- **Beyond 8 m** the distance error grows: at 8 to 12 m 16.2 % of the trusted readings are off by more than 10 %, at 12 to 20 m 30.0 %. The last training of the network
  changed how many of the trusted readings are more than 10 % too far. On 144 rendered scenes that it had not seen: at 2 to 4 m 0.60 instead of 0.59 %, at 4 to 8 m 1.46 instead of 1.40 %, at 8 to 12 m 2.91 instead of 2.81 %, at 12 to 20 m 4.44 instead of 4.22 %.
- **Above and below:** no camera pair sees higher than 68 or lower than 52 degrees. The map builder clears nothing there; it also learns nothing. Already from 35 degrees on, plain surfaces are weak: a ceiling or floor without texture,
  1 to 4 m away, is open in 20 to 36 % of these directions (rendered rooms †). In a real hall it was 7 % upwards and at most 0.25 % downwards †. Turning the drone does not help. Climb and sink slowly.
- **On the ground:** while the drone stands on the floor, the floor can be read as 0.3 to 0.5 m away, up to the horizon (seen with an earlier network). Put the drone on a table or a box to judge the cloud.
- **Narrow gaps:** a gap between two objects that is narrower than about 3.6 degrees (0.2 m at 3 m) can be closed by safe points.
- **Seen by one camera only:** behind the edge of a near object only one camera of a pair sees the background. Such readings are guesses and mostly lack trust.

## Check an obstacle yourself

Record a set of pictures in front of the obstacle and look at the cloud ([docs/tools.md](tools.md#depth_offline-the-node-without-ros)). For a box-shaped obstacle with a known place,
`scripts/obstacle_check.sh` counts what the map builder would clear ([tools.md](tools.md#obstacle_checksh)).
