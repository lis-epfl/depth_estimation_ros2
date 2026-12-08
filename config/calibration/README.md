# Per-drone calibration

Put the calibration of THIS drone here as `kalibr_imucam_chain.yaml` (the default `calibration_file` of the node), or point
`calibration_file` at the file the VIO already uses. Files in this folder are ignored by git, except the example.

Format: a kalibr / OpenVINS camera chain with `cam0` .. `cam3` (the order of `input_image_topics`, CAM_A .. CAM_D), each with

- `intrinsics: [fx, fy, cx, cy]`, `distortion_model: equidistant`, `distortion_coeffs: [k1, k2, k3, k4]`, `resolution: [w, h]`
- `T_imu_cam` (camera to IMU / body, as OpenVINS writes it) or `T_cam_imu` (its inverse, as kalibr writes it).
  A camera-only chain (`T_cn_cnm1`) also works when the node gets `body_from_calib` = the pose of cam0 in the body frame.

Optional, from the fleet's self-calibration: `lens_terms.env` (`lens_terms_file`) and the image-circle radii (`lens_theta_max`).

`example_kalibr_imucam_chain.yaml` is a nominal rig (ideal mounting, typical lens values) to try the node; it is not a calibration.

## Settings of this drone that survive package updates

`drone_params.yaml` in this folder (ignored by git) is loaded after the package's parameter file when it exists. Example:

```yaml
depth_estimation_node:
  ros__parameters:
    lens_terms_file: "/home/lis/ros2_swarmnxt_ws/src/depth_estimation_ros2/config/calibration/lens_terms.env"
    lens_theta_max: [1.808444, 1.808444, 1.808444, 1.818816]
    body_mask_dir: "/home/lis/ros2_swarmnxt_ws/src/depth_estimation_ros2/config/body_masks/nxt3"
    trust_min: 0.9
```
