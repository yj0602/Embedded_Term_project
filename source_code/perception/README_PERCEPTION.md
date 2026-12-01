# Member B 인식 모듈

기존 팀 저장소의 `INTERFACE.md` 초안을 기준으로 추가한 독립 모듈이다.
팀 공통 스키마를 동결하거나 A/C의 정책·FSM·IK를 구현하지 않는다.

## 출처와 파일

- `vision.py`, `calibrate.py`: `embedded/team7_advanced_pick_place/pickplace/`의 Member B 구현을 가져와 개선했다.
- `vision_geometry.py`: 원래 `core.py`에서 인식에 필요한 정사각형 yaw 계산만 분리했다. 기존 27차원 Observation, FSM, TCP, 제어 상수는 가져오지 않았다.
- `vision_node.py`: 원래 영상 callback 구조를 팀 필드와 유효성 처리에 맞게 재작성했다.
- `messages.py`: ROS와 분리한 JSON 레코드·freshness 검증.
- `vision_evaluate.py`: Handoff의 Member B 평가 도구를 기반으로 음성 표본·오류 집계·실행 파일 해시를 추가했다.
- `config/vision.json`: 원래 프로젝트의 class/HSV 설정. `cube1`과 초록색은 예시이며 실제 배정 색상·학습 클래스를 확인해야 한다.
- `config/*_TEMPLATE.csv`: 측정점 및 평가 정답 헤더. 실제 데이터가 아니다.
- `requirements-perception.txt`: 팀 문서의 Python 3.12 PC 환경용.
- `requirements-test.txt`: 이번에 사용한 격리 Python 3.14 테스트 환경용.
- `../tests/test_perception*.py`: 기하·보정·메시지·평가 테스트. 기존 A 테스트는 변경하지 않았다.

`course_vision/`, 실습 원본, 가중치, 이미지, 데이터셋은 가져오지 않았다.
실습 도구는 Jetson의 기존 `~/week7`에서 실행한다. 측정 자료·모델·결과는 이 모듈의
`local/`, `results/` 등 Git 제외 경로에 보관한다. 기본 `.venv/`도 제외한다.

## 인식 Logic과 한계

1. 보정 JSON의 `validated=true`, `frame_id=base_link`, K/dist/R/t, 해상도, 실측 `surface_z_m`을 확인한다.
2. 로컬 학습 모델과 같은 이름의 `.vision.json`에서 클래스 순서·출력 영상 크기를 대조한다.
3. YOLO의 해당 class box를 confidence 순으로 검사한다. box 안의 HSV 윤곽을 추출한다.
4. 렌즈 왜곡을 보정한 광선과 `surface_z_m + 0.025` 평면의 교점을 구한다.
5. 미터 좌표 윤곽에 `minAreaRect`를 적용하고 크기·비율·채움 정도로 거른다.
6. 중심 Z는 `surface_z_m + 0.0125`, yaw는 +Z 반시계 방향의 `[-π/4, π/4)` 대표값이다.

큐브가 판 위에 직립해 있고 윤곽이 윗면을 표현한다는 가정이다. 깊이 센서나 6D pose가 아니다.
부분 가림·옆면·같은 색 배경을 완벽하게 구분하지 못한다. 정사각형의 90도 대칭 때문에
절대 360도 방향을 복원하지 않는다. `confidence`는 YOLO box 점수이며 자세 정확도 확률이 아니다.

ROS에서는 `plane_valid` parameter가 기본 false다. 물체가 직립·정지한 작업면 위에 있다는 조건을
운영자(무동작 검사) 또는 합의한 C의 제어 흐름이 확인해야 true로 전환한다.
파지·리프트·운반에서는 false로 되돌려야 한다. 이 parameter는 실제 접촉을 감지하지 않는다.
자동 제어 연결 전 C는 상태 전환과 parameter 적용 완료를 동기화하고, 자체적으로도 vision 소비를 제한해야 한다.

## 개인 PC 실행 순서

현재 PC에는 Python 3.12가 없어서 아래 격리 환경으로 합성 테스트를 실행했다.
저장소 루트의 PowerShell에서:

```powershell
# 이미 만든 환경이 있으면 venv 생성과 설치는 생략
py -3.14 -m venv source_code/perception/.venv
& .\source_code\perception\.venv\Scripts\python.exe -m pip install -r source_code/perception/requirements-test.txt
$visionPython = (Resolve-Path .\source_code\perception\.venv\Scripts\python.exe).Path
Set-Location source_code
& $visionPython -B -m unittest discover -s tests -p 'test_perception*.py' -v
& $visionPython -m pip check
& $visionPython -m perception.calibrate --help
& $visionPython -m perception.vision --help
& $visionPython -m perception.vision_evaluate --help
```

YOLO 추론은 별도의 Python 3.12 호환 환경에서 `requirements-perception.txt`를 설치하거나 Jetson에서 한다.
기존 RL 환경에 무조건 추가 설치하지 않는다. 이번 테스트 환경에는 torch/ultralytics/ROS2를 설치하지 않았다.
실제 `.pt`, `.vision.json`, 보정 JSON이 준비되면 `source_code`에서:

```powershell
# Python 3.12 YOLO 환경을 활성화한 상태
python -m perception.vision --model perception/local/vision_pose_best.pt --calibration perception/local/camera.json --image perception/local/test_01.png --output perception/local/detection.png --device cpu
python -m perception.vision_evaluate --model perception/local/vision_pose_best.pt --calibration perception/local/camera.json --truth perception/local/ground_truth.csv --out perception/results/eval_001 --device cpu
```

설정 기본 경로는 모듈 위치 기준이다. `--model`, `--calibration` 등 사용자 상대 경로는 실행 디렉터리 기준이다.
출력 디렉터리는 새 이름을 사용한다. calibration과 평가 결과의 기존 파일을 덮어쓰지 않는다.

## YOLO 학습: Jetson의 수업 환경

1. 기존 `~/week7`의 학습 모델과 데이터부터 확인한다. 재사용할 수 있는 팀 모델이 있으면 먼저 새 장면에서 평가한다.
2. 수업 환경의 NVIDIA torch/torchvision과 GStreamer OpenCV를 보존한다. PC requirements를 Jetson에 설치하지 않는다.
3. `week07_vision_control/config/vision.yaml`의 cube1/cube2 색상과 tip 기준을 확인한다. 클래스 순서 변경 시 기존 라벨·모델과 섞지 않는다.
4. 시작 영역뿐 아니라 목표 영역, 위치·yaw·조명·가림·빈 작업판을 촬영한다. 거의 같은 연속 사진이 train/validation/test에 섞이지 않도록 별도 촬영 세션을 남긴다.

```bash
source ~/ros2_base/install/setup.bash
source ~/week7/.venv/bin/activate
cd ~/week7
python3 -c "import torch, cv2, rclpy, cv_bridge; print(torch.__version__, torch.cuda.is_available()); print(cv2.__version__)"
python3 yolo_dataset_tool.py
python3 yolo_dataset_tool.py --prepare-only
python3 yolo_finetune.py --epochs 1 --name team7_environment_check
python3 yolo_finetune.py --name team7_cube_training
python3 yolo_pose_live.py
```

1 epoch는 환경 점검일 뿐이다. 기본 수업 설정은 최대 100 epochs, batch 4, patience 20, GPU 0, AMP off다.
메모리 부족이면 `--batch 2 --workers 0`을 검토한다. 촬영·live 추론을 종료한 후 학습한다.
`week07_vision_control/models/vision_pose_best.pt`와 `vision_pose_best.vision.json`을 한 쌍으로 보관한다.
`yolo11n-pose.pt`는 시작용 범용 가중치이며 큐브 학습 완료 모델이 아니다.
학습 seed·데이터 분할·로그·모델 선택 근거를 저장한다. 이 세션에서는 실제 학습하지 않았다.

## 카메라 보정

카메라 위치·렌즈·영상 크기·crop/resize/flip을 먼저 고정한다. 수업 파이프라인은 1920×1080을
640×480으로 stretch한다. intrinsic 사진도 **최종 /top_cam과 동일한 변환**을 적용해야 한다.
출력 크기만 같아도 crop/flip이 다르면 호환되지 않는다. 카메라가 움직이면 extrinsic을 다시 측정한다.

1. Intrinsic: 실제 체커보드의 내부 코너 수와 사각형 변 길이를 측정한다. 위치·기울기가 서로 다른 사진을 10장 이상 성공 검출해야 한다.
2. Extrinsic: 보드의 6개 이상 비공선 기준점에 대해 `u,v,x,y,z`를 측정한다. 좌표는 m, `base_link` 기준이다.
3. 독립 검증점 최소 4개를 따로 측정한다. 보정점 재사용이나 1 mm 이내 중복은 거부한다.
4. 작업면 높이 `surface_z_m`를 실측한다. MuJoCo 상수를 실물 측정값처럼 사용하지 않는다.

`source_code`에서 아래 placeholder를 실제 측정값으로 바꿔 실행한다.

```text
python -m perception.calibrate intrinsics --images "perception/local/calibration/*.png" --cols <가로_내부코너수> --rows <세로_내부코너수> --square <실측_변길이_m> --out perception/local/intrinsics.json
python -m perception.calibrate extrinsics --intrinsics perception/local/intrinsics.json --points perception/local/board_points.csv --validation perception/local/validation.csv --surface-z-m <실측_Z_m> --out perception/local/camera.json
```

CSV 헤더는 `u,v,x,y,z`다. 체커판 한 칸은 과제에서 60 mm지만 별도 intrinsic 보정판 치수와 혼동하지 않는다.
빨간 인쇄 기준점은 `(0.270,0)`이고 베이스 원점이 아니다. 공식 탑뷰 위 +X, 왼쪽 +Y를 확인한다.
출력의 `validated`는 독립 검증 최대 오차 ≤5 mm 및 보정점 reprojection RMS ≤2 px일 때만 true다.
이는 후보 내부 기준이며 교수님이 정한 인식 정확도 기준이 아니다. 실패하면 JSON은 진단용으로 남고 CLI는 실패 종료한다.
Camera 로더는 실패 보정을 거부한다. 낮은 보드 오차만으로 큐브 윗면 추정 정확도를 보장하지 않는다.

## 평가 자료

`config/ground_truth_TEMPLATE.csv`의 `image,x_m,y_m,yaw_deg,present`를 복사해 실제 독립 측정값을 채운다.
이미지 경로는 CSV 위치 기준이다. `present=1`은 큐브가 있고 세 좌표가 필수다.
`present=0`은 빈 작업판이며 좌표 칸은 비운다. 기존 4열 CSV는 present=1로 처리한다.

`trials.csv`, `summary.json`, overlay PNG를 생성한다. positive 표본 중 valid 비율,
XY Euclidean 오차(mm)와 90도 대칭 yaw 오차(deg)의 mean/max/RMSE,
negative 표본의 false positive/true negative 수, 이미지·추론 오류 수를 기록한다.
오차 통계는 유효 positive만 포함하므로 반드시 valid rate와 같이 해석한다.
각 행의 inference_ms는 detector 호출 시간이며 전체 ROS 지연이나 GPU benchmark가 아니다.
모델·설정·보정·정답 CSV의 SHA-256도 기록한다.

## Jetson ROS 실행 순서: 로봇 무동작 검증

```bash
source ~/ros2_base/install/setup.bash
source ~/week7/.venv/bin/activate
cd ~/week7
# 수업 패키지가 아직 설치되지 않은 경우에만
colcon build --base-paths week07_vision_control --symlink-install --packages-select week07_vision_control
source install/setup.bash
# 실제 Python 경로를 명시해 가상환경의 카메라/ROS 의존성을 사용
python3 -m week07_vision_control.top_camera_publisher
```

다른 터미널에서 같은 환경과 팀에서 합의한 ROS_DOMAIN_ID를 적용한다.
저장소의 실제 경로로 이동하고 아래 보정 경로를 준비한다. Windows 테스트 venv는 복사하지 않는다.

```bash
source ~/ros2_base/install/setup.bash
source ~/week7/.venv/bin/activate
source ~/week7/install/setup.bash
cd /실제경로/Embedded_Term_project/source_code
ros2 topic info /top_cam --verbose
python3 -m perception.vision_node --model "$HOME/week7/week07_vision_control/models/vision_pose_best.pt" --calibration perception/local/camera.json --device 0
```

별도 ROS 터미널에서 큐브가 판 위에 직립하고 로봇이 정지한 상태인지 확인한 후:

```bash
ros2 param set /team7_vision plane_valid true
ros2 topic echo /pickplace/cube
# 판 위 가정이 더 이상 유효하지 않을 때
ros2 param set /team7_vision plane_valid false
```

입력 가림, 빈 판, 카메라 종료·재개, stale timestamp, debug 표시, 해상도 불일치를 시험한다.
한 카메라를 수집 도구와 publisher에서 동시에 열지 않는다. 본 노드는 로봇 명령을 발행하지 않는다.

## A/C 통합 Interface: 초안 adapter

| 항목 | 현재 adapter |
|---|---|
| 입력 | `/top_cam`, `sensor_msgs/msg/Image`, uint8 BGR 변환 |
| 출력 | `/pickplace/cube`, `std_msgs/msg/String` JSON |
| Debug | `/pickplace/debug_image`, `sensor_msgs/msg/Image` |
| 이미지 QoS | best effort, volatile, depth 1 |
| 결과 QoS | reliable, volatile, depth 1 |
| timestamp | 입력 영상 header의 ROS 시각. PC·Jetson·시뮬레이션은 같은 clock 기준 필요 |
| 기본 freshness | max age 0.5 s, 미래 허용 0.05 s. 실측 후 팀 합의 대상 |

```json
{"stamp_s": 12.3, "frame_id": "base_link", "center_xyz_m": [0.3, 0.0, 0.02], "yaw_rad": 0.2, "valid": true, "confidence": 0.8}
```

위 숫자는 형식 예시이며 실측 결과가 아니다. invalid는 같은 6개 키를 유지하되
`center_xyz_m=null`, `yaw_rad=null`, `valid=false`, `confidence=0`이다.
구버전 `xyz/yaw/stamp/frame` alias는 제공하지 않는다. 현재 팀 저장소에는 이를 소비하는 코드가 없다.
이 invalid 표현·topic·타입은 B adapter의 제안이며 공통 `INTERFACE.md`를 수정하거나 확정한 것은 아니다.

C는 `valid`·frame·finite·age를 검사하고, invalid를 원점으로 대체하지 않는다.
카메라 입력 중단 시 마지막 영상 timestamp를 유지한 invalid heartbeat를 보낸다.
중복·역순·오래된·미래 영상은 거부하고, 추론 뒤에도 age를 재검사한다.
단일 executor에서 추론 자체가 멈추면 watchdog도 실행할 수 없으므로 **소비자의 독립 timeout은 필수**다.
가림/운반은 C와 공통 추정기가 FK를 사용하며 B가 임의로 cube 위치를 유지하지 않는다.
28차원 관측 조립, yaw→wrist_roll 변환, 단계 전환, 최종 성공 판단은 이 모듈 밖의 책임이다.
ROS remapping은 `--ros-args -r /top_cam:=/실제토픽` 형식으로 지정할 수 있도록 인자를 분리했다.

## 검증 기록과 남은 작업

2026-12-01: Windows Python 3.14, NumPy 2.3.5, OpenCV 4.13.0에서 단위 테스트 19개가 통과했다.
`pip check`도 통과했다. 기울어진 카메라·렌즈 왜곡의 투영 역변환, 실측 높이 전달,
CSV→solvePnP→보정 JSON→역투영 경로, 독립 검증점 검사, 메시지와 평가 집계를 확인했다.
평가 테스트는 YOLO Detector를 mock으로 대체했다. missing.png 경고는 의도적으로 만든 파일 누락 시험이다.
검사 중 원본의 CSV 열 slice가 비연속 배열이라 solvePnP가 실패하는 버그를 발견하고
`np.ascontiguousarray`로 수정한 뒤 통과했다.
실측 calibration, 실제 YOLO 학습/추론, ROS2 callback/QoS, Jetson 성능, 실물 정확도는 검증하지 않았다.
기존 Pick-and-place 테스트 3개 모듈도 실행을 시도했으나 `mujoco`/`gymnasium` 미설치로 import 단계에서 실패했다.
기존 파일 351개는 작업 전후 SHA-256이 동일했다. A/C 소스·공통 인터페이스·기존 의존성은 수정하지 않았다.
합성 검사를 실물 성능으로 보고하지 않는다. Python 3.12 팀 환경 및 Jetson에서의 재검증은 남아 있다.
