# The refinement stage

(Network [`f10`](f10.md) runs without this stage: it has a last stage of its own.)

You need this page only if you want to change the stage or compare its weight files. On the drone leave everything at `auto`.

Far away the shift between two cameras is small: about 2 pixels at 10 m. The network's usual error of 0.05 pixels is then 3 % of the distance. The refinement stage (mode `refine`) looks once more at the pictures at full
resolution (4.4 pixels per degree), compares 13 shifts within 1.5 pixels around the network's value, and corrects it. It costs about 1.5 ms with `f9` and 2.0 ms with `f8` and `f7`.

- It never moves a pixel near a depth edge farther away if the pixel may belong to something thin. This keeps wires and poles.
- It changes the distance, never the trust and never the number of points.
- `depth_mode:=f7` runs without it. (An empty `refine_model` does not switch it off: it stands for the default file.)

## Weight files

Set with `refine_model`; files in `models/`. Error = share of pixels at 8 to 12 m that are off by more than 10 %, on the project's development pictures, with a standard engine of network `f7`: only the comparison between the rows counts.
Times: whole set on the Orin NX at 612 MHz, `columns:=1`.

| File | Error at 8 to 12 m | Time per set | When to use it |
|---|---|---|---|
| `f7_refine_r37c2b.frf` | - | - | **default with `f9`**; trained behind networks at twice the column rate |
| `f7_refine_r26_fast.frf` | 9.99 % | 38.8 ms | **default with `f8` and `f7`** |
| `f7_refine_r26_min.frf` | 10.18 % | 38.5 ms | shortest time |
| `f7_refine_r25.frf` | 10.26 % | 39.4 ms | finds thin objects and wires 0.2 to 0.4 points more often than the default |
| `f7_refine_r25_fast.frf` | 10.83 % | 39.1 ms | |
| `f7_refine_r24c2w.frf` | 11.02 % | 39.4 ms | |
| `f7_refine_r24c2.frf`, `f7_refine_r24.frf`, `f7_refine_r24_fast.frf`, `f7_refine.frf` | 11.0 to 11.4 % (measured without the engine's offset) | 39.1 to 39.5 ms | to repeat older results |
| `f7_refine_r28_xsm65_p1.frf` | | | part of `refine4`; the only one that works with the protection mask |

The network without the stage: 36.8 ms, 16.2 % (with the first file of the stage 11.9 % in the same test).

`f7_refine_r37c2b.frf` against `f7_refine_r26_fast.frf`, both behind `f9` (a slightly earlier state of it), trusted pixels off by more than 10 % on scenes that no training saw: 4 to 8 m 1.66 against 1.68 %, 8 to 12 m 3.79
against 3.87 %, 12 to 20 m 8.61 against 8.72 %. It finds wires beyond 8 m about one point less often, and beyond 12 m outdoors it is slightly worse.

Weight files know their version: a build of the package that is too old for a file refuses it with a message.

## Engine offset

`disp_offset` adds a constant to every shift. Standard engines read about 0.0165 grid pixels too low (0.9 % of the distance at 10 m). All files from `f7_refine_r25` on, the two defaults included, correct this themselves: **leave `disp_offset` at 0.0**. Only with older
files `0.0165` removes the error (with slightly more false alarms beside wires). With any other value than 0 `f9` cannot run.

## Protection mask

`protect_model: "f7_protect_r30.fpd"` lets a small network decide where the rule for thin objects applies, instead of at every depth edge. It needs a file with the rule it was trained for (`refine_model: "f7_refine_r28_xsm65_p1.frf"`); with any
other the node stops at the start and says so. With a standard engine it brings the error at 8 to 12 m from 9.7 to 9.5 % for 0.7 ms. It is part of `refine4`; `f9` cannot run with it.

## Mode refine4

For recordings, not for flights: it does not keep 25 Hz at 612 MHz and does not go with `f9`: use `network:=f8`. In this order, after the network at the standard column rate:

1. At depth edges a small network decides whether a pixel belongs to the front or to the back.
2. The refinement stage with its protection mask.
3. A second smoothing step without a network.
4. On smooth surfaces only the mean and the finest part of the correction are kept.
5. The merge takes only pixels of the same surface together.

Pixels off by more than 10 % (network `f7`, development pictures, on the Orin NX), `refine` against `refine4`: 0.3 to 7 m 5.13 against 4.72 %, 8 to 12 m 10.23 against 9.14 %. Its files and settings are fixed; `refine_model`, `refine_model2`, `protect_model` and
`disp_offset` have no effect.

## New weights

`python3 scripts/export_refine.py <checkpoint> models/<name>.frf --smooth 2,1.5,0.1,0.3 --guard 0,3,3 --prot 0.75` writes a weights file from a PyTorch checkpoint. `depth_offline --refine-model <file> --refine-debug --dump disp_net,disp_ref`
writes the shift before and after the stage.
