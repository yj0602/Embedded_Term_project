# Member B: 실물 Top Camera 검증 기록

이 문서는 실습실에서 실제로 측정한 값만 기록한다. 아직 측정하지 않은 값은 빈칸으로 두며, simulation 결과를 physical result로 대체하지 않는다.

## 고정해야 할 camera pipeline

| 항목 | 기록값 |
| --- | --- |
| ROS 2 image topic / message type | |
| Encoding, width x height, fps | |
| Camera serial / mounting / focus | |
| Crop, resize, flip | |
| ROS clock domain / `ROS_DOMAIN_ID` | |
| Backend primary / fallback | YOLO reuse / HSV contour |

## Board calibration

- Checker square: **60 mm = 0.060 m**.
- Red printed reference: **(0.270, 0.000) m** in `base_link`.
- Top view image direction: up = **+X**, left = **+Y**. Confirm this by two independently measured board points before accepting the axis direction.
- Target center: **(0.390, 0.000) m**.
- Cube side: **0.025 m**. The visible top contour must project to `surface_z_m + 0.025`; reported cube center Z is `surface_z_m + 0.0125`.

Record intrinsic image count, checker dimensions, square length, `surface_z_m`, calibration JSON filename, reprojection RMS, independent validation mean/max XY error. A changed crop/resize/flip/camera pose invalidates calibration.

## Test matrix

For each backend, take independent ground truth and fill `config/lab_measurements_TEMPLATE.csv` (copy it to ignored `perception/local/`).

| Condition | Minimum trials | Record |
| --- | ---: | --- |
| Workspace positions including red reference and target | 5 | XY/yaw error, valid, confidence |
| yaw across square symmetry | 4 | 0°, 22.5°, 45°, 67.5°; compare modulo 90° |
| lighting | 3 | normal / dim / glare or shadow |
| partial occlusion by arm or hand | 3 | miss / false positive / recovery |
| repeated/static image timestamp | 1 | must not become a fresh policy detection |
| cube lifted above board | 1 | plane-projection XY bias; do not use as board pose |

Processing latency is `received_at_s - captured_at_s` only when both timestamps share a clock. Separately log detector processing time (`processing_ms`).

## ROS 2 evidence capture

Start the vision node with `plane_valid=false`, confirm its input/output, then enable only after calibration and board-contact checks. Record the raw image, B result, and debug overlay together; this is the evidence for frame rate, valid/miss rate, repeated timestamps, and occlusion behavior.

```bash
ros2 topic info /top_cam --verbose
ros2 topic hz /top_cam
ros2 topic hz /pickplace/cube
ros2 topic echo /pickplace/cube
ros2 bag record /top_cam /pickplace/cube /pickplace/debug_image
```

Stop the bag after each labelled condition and store it outside Git. When analysing the bag, use the image header `stamp_s` as capture time; do not treat a later bag receive time or repeated record as a new image. Save representative raw/debug frames for normal, failed, and occluded cases.

## Policy and C handoff

ROS message remains `/pickplace/cube`, `std_msgs/msg/String`, with `stamp_s`, `frame_id=base_link`, `center_xyz_m[3]`, `yaw_rad`, `valid`, `confidence`.

The policy adapter converts only fresh valid records into `CubeDetection(plane_xy_m, yaw_rad, captured_at_s)`. The 33D observation uses XY at 24–25, `sin(4*yaw), cos(4*yaw)` at 26–27, validity at 30, and detection age at 31. It does not change normalization or any other observation element.

For C: accept only `valid=true`, `base_link`, finite values, and a fresh stamp. Invalid/missing/stale frames must not generate or reuse a target pose. Any FK-based occlusion/held-cube estimate needs a separate A/C agreement before it changes policy observation meaning.
