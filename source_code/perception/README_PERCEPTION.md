# Member B Perception

이 모듈은 공통 `INTERFACE.md`를 바꾸지 않고 영상에서 25 mm cube의 중심, square-symmetry yaw, `base_link` 좌표를 산출한다. robot joint, IK, FSM, SAC policy는 범위 밖이다.

## 프로젝트 기준

- 필수 learning은 SAC reinforcement learning이다.
- 새 YOLO dataset 수집, labeling, training은 필수 조건이 아니다.
- 기존 Week 7 checkpoint가 있으면 재사용해 평가한다. 새 training은 성능 개선이 필요할 때의 **선택 기능**이다.
- checkpoint가 없을 때는 HSV color filtering + contour fitting으로 같은 결과 형식을 생성하고 평가할 수 있다.

## 구성

- `vision.py`: `auto` / `yolo` / `hsv` detector, metric XY/yaw, overlay CLI.
- `calibrate.py`: checkerboard intrinsic 및 독립 validation point가 있는 `base_link` extrinsic calibration.
- `vision_node.py`: `/top_cam` → `/pickplace/cube` ROS2 adapter.
- `sim_adapter.py`: MuJoCo `render_camera()` RGB frame만으로 동일 JSON record 생성.
- `sim_camera.py`: Team A MuJoCo `top_view` camera model을 OpenCV calibration으로 변환; cube state를 읽지 않음.
- `sim_evaluate.py`, `vision_evaluate.py`: seeded simulation / held-out physical image error evaluation.
- `policy_adapter.py`: ROS JSON 한 건을 현재 `CubeDetection(plane_xy_m, yaw_rad, captured_at_s)` 계약으로 안전하게 변환한다.
- `LAB_CAMERA_VALIDATION.md`: 실습실 top camera 보정·오차·지연·가림 검증과 C handoff 기록 양식.
- `requirements-perception.txt`: HSV/core dependency. `requirements-yolo-optional.txt`: 기존 YOLO checkpoint 재사용 시에만 설치.

## Detection logic

1. 보정 JSON은 `validated=true`, `frame_id=base_link`, `K/dist/R/t`, `surface_z_m`, `cube_side_m=0.025`를 가져야 한다.
2. `--backend auto`는 `--model`이 제공되면 YOLO ROI + HSV contour, 없으면 전체 image HSV contour를 사용한다. YOLO miss 뒤 HSV로 자동 전환하지 않아 평가 알고리즘이 섞이지 않는다.
3. contour pixel을 top plane (`surface_z_m + 0.025`)으로 투영한 뒤 metric plane에서 square fit한다. center Z는 `surface_z_m + 0.0125`이다.
4. yaw는 90° symmetry로 `[-pi/4, pi/4)`에 wrap한다. HSV `confidence`는 YOLO probability가 아니라 contour shape/fill quality다.

## 공통 interface

입력은 `/top_cam`의 BGR8 `sensor_msgs/msg/Image`, 출력은 `/pickplace/cube`의 `std_msgs/msg/String` JSON이다. schema는 고정이며 `INTERFACE.md`를 수정하지 않는다.

```json
{"stamp_s": 12.3, "frame_id": "base_link", "center_xyz_m": [0.3, 0.0, 0.02], "yaw_rad": 0.2, "valid": true, "confidence": 0.8}
```

Invalid는 `center_xyz_m=null`, `yaw_rad=null`, `valid=false`, `confidence=0`이다. C는 `valid`, timestamp age, frame, finite value를 확인한 뒤에만 FSM/IK에 전달해야 한다. B는 cached pose를 재발행하지 않는다.

## 33D policy adapter

`JsonCubeDetector(episode_origin_stamp_s)`는 `/pickplace/cube` JSON을 받아, 새롭고 유효한 `base_link` record만 `CubeDetection(plane_xy_m, yaw_rad, captured_at_s)`로 한 번 반환한다. `stamp_s`는 episode origin을 빼서 policy clock으로 바꾼다. 같은 image stamp의 반복, 역순 stamp, invalid/wrong-frame/nonfinite record는 `None`이므로 기존 `PolicyObservation`은 detection age만 증가시킨다.

따라서 33D observation의 24–25 (normalized plane XY), 26–27 (`sin(4*yaw)`, `cos(4*yaw)`), 30 (valid), 31 (age)만 공통 모듈이 채운다. B adapter는 normalization, remaining time, joint/TCP 값, 6D action 계약을 바꾸지 않는다. 실습실 측정 절차와 CSV 기록 양식은 [LAB_CAMERA_VALIDATION.md](LAB_CAMERA_VALIDATION.md)를 따른다.

## PC: unit test와 MuJoCo evaluation

```powershell
py -3.14 -m venv source_code/perception/.venv
& .\source_code\perception\.venv\Scripts\python.exe -m pip install -r source_code/perception/requirements-test.txt
$visionPython = (Resolve-Path .\source_code\perception\.venv\Scripts\python.exe).Path
Set-Location source_code
& $visionPython -B -m unittest discover -s tests -p 'test_perception*.py' -v
& $visionPython -m pip check
```

Team A environment dependency가 설치된 Python에서 seeded camera evaluation을 실행한다. detector에는 `env.render_camera()` 영상만 전달하고, Gym diagnostic state는 최종 error 계산에만 쓴다.

```powershell
python -m perception.sim_evaluate --backend hsv --seeds 0 1 2 3 4 5 6 7 8 9 --out perception/results/sim_hsv_001
```

기존 Week 7 model과 옆의 `.vision.json` contract가 있을 때만 optional dependency를 설치한다.

```powershell
python -m pip install -r perception/requirements-yolo-optional.txt
python -m perception.sim_evaluate --model perception/local/vision_pose_best.pt --backend yolo --seeds 0 1 2 3 4 5 6 7 8 9 --out perception/results/sim_yolo_001
```

## Jetson: calibration, evaluation, ROS2

1. `/top_cam`의 size/encoding/crop/resize/flip을 확정하고, 같은 pipeline으로 intrinsic image 10장 이상을 촬영한다.
2. m 단위 `base_link` 6개 이상 board point와 별도 4개 이상 validation point로 extrinsic 및 `surface_z_m`을 만든다.
3. 기존 model이 있으면 YOLO, 없으면 HSV로 node를 실행한다.
4. plane/rest condition과 calibration 유효성을 확인한 뒤에만 `plane_valid=true`로 둔다.

```bash
source ~/ros2_base/install/setup.bash
source ~/week7/.venv/bin/activate
cd /actual/path/Embedded_Term_project/source_code

# checkpoint 없이 가능한 path
python3 -m perception.vision_node --backend hsv --calibration perception/local/camera.json

# existing Week 7 checkpoint reuse
python3 -m perception.vision_node --backend yolo \
  --model "$HOME/week7/week07_vision_control/models/vision_pose_best.pt" \
  --calibration perception/local/camera.json --device 0
ros2 param set /team7_vision plane_valid true
ros2 topic echo /pickplace/cube
```

실물 accuracy는 independent ground truth CSV로 기록한다.

```bash
python3 -m perception.vision_evaluate --backend hsv --calibration perception/local/camera.json \
  --truth perception/local/ground_truth.csv --out perception/results/real_hsv_001
```

## 검증 상태

Windows Python 3.14에서 synthetic geometry, calibration, interface, HSV fallback, RGB-to-BGR simulation adapter tests를 실행했다. 이것은 real camera calibration, real cube HSV threshold, ROS2 QoS/callback, Jetson performance, MuJoCo renderer, existing YOLO inference, physical accuracy를 검증한 것은 아니다. 실험 전에는 완료라고 기록하지 않는다.

`local/`, `results/`, model weights, datasets, course materials, virtual environments는 Git에 올리지 않는다.
