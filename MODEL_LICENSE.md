# Licence of the network weights

The source code of this package is licensed under Apache-2.0 (as the previous versions of the package).

The files in `models/` (`f7_b224_s2d.onnx` and the calibration ranges that belong to it) are **not** Apache-2.0. The network was trained
with knowledge distillation from [S2M2](https://github.com/junhong-3dv/s2m2) and its architecture derives from S2M2. S2M2 is released
under the Creative Commons Attribution-NonCommercial 4.0 licence, so the weights are distributed under the same terms:

**CC BY-NC 4.0 — non-commercial use only**, https://creativecommons.org/licenses/by-nc/4.0/

Training data: TartanAir v2, UnrealMVS / OmniMVS-style synthetic sets and procedurally generated scenes, rendered through the lens model
of the OmniNxt rig. Check the licences of those datasets before any use beyond research.

`models/f8_b224_s2d.onnx` (network `f8`, round 35) and its calibration ranges and prebuilt engines: the same architecture and the same
**CC BY-NC 4.0** terms. It was trained in addition on real fisheye stereo pairs whose range labels come from the S2M2 network
(CC BY-NC 4.0): recordings of the OmniNxt fleet, the TUM-VI dataset (CC BY 4.0) and the UZH-FPV drone racing dataset
(CC BY-NC-SA 3.0: non-commercial, share-alike), and on more TartanAir v2 viewpoints. No image of those datasets is part of this
repository. Whether weights trained on a share-alike dataset fall under its share-alike clause is not settled; treat `f8` as
non-commercial research material and check before any other use.

`models/f8_b224_s2d_c20.onnx` (network `f8` at twice the column rate, round 36: the `f8` weights trained further on the same
data for that view) and its prebuilt engine: the same terms as `f8`.

`models/f7_refine.frf`, `models/f7_refine_r24.frf`, `models/f7_refine_r24_fast.frf`, `models/f7_refine_r24c2.frf`, `models/f7_refine_r24c2w.frf`, `models/f7_refine_r25_fast.frf`, `models/f7_refine_r25.frf`, `models/f7_refine_r26_fast.frf` and `models/f7_refine_r26_min.frf` (the fine refinement stage of rounds 23 to 26, trained on top of the frozen network and exported by
`scripts/export_refine.py`) are derived from the same pipeline and is distributed under the same **CC BY-NC 4.0** terms.

The CUDA kernels in `src/sph_fused.cu`, `src/fisheye_pieces.cu`, `src/fine_refine.cu` and `src/fine_refine_lat.cu` are original work of this project and are covered
by the Apache-2.0 licence of the code.
