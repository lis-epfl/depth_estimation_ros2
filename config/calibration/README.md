# Per-drone calibration

Put the calibration of THIS drone here as `kalibr_imucam_chain.yaml` (the default `calibration_file` of the node), or point
`calibration_file` at the file the VIO already uses. Files in this folder are ignored by git, except the example.

Format: a kalibr / OpenVINS camera chain with `cam0` .. `cam3` (the order of `input_image_topics`, CAM_A .. CAM_D), each with

- `intrinsics: [fx, fy, cx, cy]`, `distortion_model: equidistant`, `distortion_coeffs: [k1, k2, k3, k4]`, `resolution: [w, h]`
- `T_imu_cam` (camera to IMU / body, as OpenVINS writes it) or `T_cam_imu` (its inverse, as kalibr writes it).
  A camera-only chain (`T_cn_cnm1`) also works when the node gets `body_from_calib` = the pose of cam0 in the body frame.

**Put the lens terms beside it**: `flight_stiffness.env` (or `lens_terms.env`), the second file of the fleet's self-calibration. The node finds it in this folder and names it in the log.
Without it distances are 7 to 17 % off. Always replace both files together. The image-circle radii (`lens_theta_max`) are optional.

`example_kalibr_imucam_chain.yaml` is a nominal rig (ideal mounting, typical lens values) to try the node; it is not a calibration.

More: [docs/calibration_and_masks.md](../../docs/calibration_and_masks.md).

## Settings of this drone that survive package updates

`drone_params.yaml` in this folder (ignored by git) is loaded after the package's parameter file when it exists, and wins over the launch arguments. Example:

```yaml
depth_estimation_node:
  ros__parameters:
    network: "f9"          # the new version on this drone; without this line the default f8 runs
    lens_theta_max: [1.808444, 1.808444, 1.808444, 1.818816]
```

Put only what this drone needs here: a line in this file wins over the package's value, also after an update that brings a better one. Look through it after every update.

`body_masks/<drone>/cam0.png` .. `cam3.png`: the body masks that were made on this drone (`scripts/make_body_masks.py` writes them there). The launch file takes them
before the package's own `config/body_masks/<drone>`. No setting is needed.
