# SAC 정책과 실물 연동 Dry-run

계약 식별자는 `pick-place-obs33-action6-v1`이다. 이번 확인 학습의 ZIP은 **시뮬레이션 검증용**이고 실물 모터 명령 승인을 받지 않았다. `inference.py`는 배열을 반환하고 `dry_run.py`는 로컬 MuJoCo 모델에서 후보 관절 목표를 계산해 JSON으로 출력한다. 두 경로 모두 ROS 2 발행이나 장치 쓰기를 수행하지 않는다.

## 프로젝트에서 실행

프로젝트 루트에서 시작한다. 학습은 기존 실행 폴더를 덮어쓰지 않으므로 재학습할 때마다 새 이름을 사용한다.

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location .\source_code
$run = ".\examples\smoke_shaped"
& $python -B -m pick_place_sac.inference --policy "$run\policy_final.zip" --observation "$run\observation_example.json"
& $python -B -m pick_place_sac.dry_run --run-dir $run
& $python -B -m pick_place_sac.dry_run --run-dir $run --feedback "$run\synthetic_feedback.json"
```

평가를 다시 실행할 때는 같은 실행 폴더와 새 출력 경로를 입력한다. `--spawn-mode random`은 공식 배치 범위에서 평가하고, 생략하면 학습 시 배치 설정을 사용한다. `--reward-mode basic|shaped`로 해당 평가의 보상 계산을 선택한다.

```powershell
& $python -B -m pick_place_sac.evaluate --run-dir $run --episodes 1 --seed 12000 --output-dir .\outputs\pick_place\sac\evaluation_lab
& $python -B -m pick_place_sac.train --steps 512 --reward-mode basic --spawn-mode fixed --run-dir .\outputs\pick_place\sac\lab_basic
```

동봉 예제 폴더에는 `policy_final.zip`, `policy_control.yaml`, `sac_config.yaml`, `run.json`, 관측·센서 예제 JSON이 들어간다. 새 학습의 `metrics.json`, Monitor CSV, TensorBoard 로그는 로컬 `outputs/`에 생성된다. 추론 모듈은 프로젝트 패키지와 NumPy·Gymnasium·Stable-Baselines3·PyTorch 환경에서 실행되며 로컬 시뮬레이션을 생성하지 않는다. 팀 전달 시에는 신뢰된 ZIP, 동일 실행의 `policy_control.yaml`과 `run.json`, 이 문서를 묶는다. `run.json`에는 학습에 실제 적용한 관절 한계와 주기가 있다.

## Observation 33개

관절 순서는 위치·속도·명령 모두 **`shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`**다. 관측은 길이 33의 1차원 `float32` 배열이며 마지막에 모든 성분을 `[-1,1]`로 자른다. (L,H)에 대한 정규화는 `2*(value-L)/(H-L)-1`이다.

| 0부터 시작하는 인덱스 | 필드 순서 | 원본 단위와 정규화 |
| --- | --- | --- |
| 0–5 | 실측 관절 위치 6개 | rad. `run.json`의 `effective_joint_low_rad`, `effective_joint_high_rad`로 정규화 |
| 6–11 | 관절 속도 6개 | rad/s. `velocity_scale_rad_s=8`로 나눔 |
| 12–17 | 마지막 적용 관절 목표 6개 | rad. 0–5와 같은 관절 한계 사용 |
| 18–20 | TCP X, Y, Z | m, `base_link`. 후보 작업공간 X `[0.18,0.42]`, Y `[-0.12,0.12]`, Z `[0.006,0.12]`로 정규화 |
| 21–23 | 접근 방향 X, Y, Z | 단위벡터. TCP 기준 `gripperframe`의 +X를 `base_link`에서 표현 |
| 24–25 | 큐브 중심의 투영 X, Y | m, `base_link`. TCP와 동일한 X·Y 범위 사용 |
| 26–27 | `sin(4*yaw), cos(4*yaw)` | yaw 입력은 rad, `base_link` +Z축 기준. 정사각형의 90° 대칭 적용 |
| 28–29 | 목표 중심 X, Y | m, `base_link`. 실제 목표 `(0.390,0.000)`을 24–25와 같은 범위로 정규화 |
| 30 | 카메라 검출 유효성 | 0 또는 1. 무효 또는 관측 만료 시 24–27을 모두 0으로 채움 |
| 31 | 마지막 유효 검출 경과 시간 | 초. 경과를 0.30 s로 나누어 `[0,1]`로 자름. 유효 검출 이력이 없으면 1 |
| 32 | 남은 시간 비율 | `(30.0 - episode_time_s) / 30.0` |

시뮬레이션 인식은 0.10 s마다 기본 Top 검출기를 확인한다. 캡처 시각은 로봇 상태와 같은 에피소드 시계로 변환한다. 큐브 좌표는 기준 평면 투영값이며 실제 공중 좌표는 시차로 달라질 수 있다. 실제 큐브 자세·턱 접촉력·배치 이력은 위 배열에 넣지 않는다.

## Action 6개와 명령 변환

모델은 아래 순서의 `float32[6]`을 출력하며 각 값은 `[-1,1]`이다. 6D의 10 ms는 시뮬레이션 기준 주기다. 스케일과 주기는 **실물 검증이 필요한 후보값**이다.

| 인덱스 | 성분 | 명령 기준과 최대 스케일 |
| --- | --- | --- |
| 0 | ΔX | 실측 TCP의 `base_link` X에 `a[0] × 0.008 m` |
| 1 | ΔY | 실측 TCP의 `base_link` Y에 `a[1] × 0.008 m` |
| 2 | ΔZ | 실측 TCP의 `base_link` Z에 `a[2] × 0.005 m` |
| 3 | Δwrist roll | 직전 적용 roll 목표에 `a[3] × 0.08 rad` |
| 4 | Δwrist flex | 직전 적용 flex 목표에 `a[4] × 0.10 rad` |
| 5 | 그리퍼 절대 목표 | `-1 → 0.055 rad`, `1 → 0.55 rad` 선형 변환. 한 주기 목표 변화는 최대 0.08 rad |

IK는 작업공간과 관절 증분을 제한한다. 팔의 첫 세 관절은 각 주기 최대 0.12 rad, IK 채택 잔차는 0.001 m다. 팔·손목 IK가 거부될 때 기존 제어기는 해당 목표를 유지하고 그리퍼 목표를 별도로 계산한다. Dry-run에서 `ik_accepted`, `reason`, `motion_scale`, `ik_residual_m`를 함께 확인한다. 이 출력은 하드웨어의 충돌·안전 검사 결과를 나타내지 않는다.

## 실습실에서 기록 프레임으로 확인

관절 상태와 마지막으로 적용한 관절 목표를 **읽기 전용**으로 기록한다. 카메라 검출이 있으면 `base_link` 평면 XY, yaw, 캡처 시각을 붙인다. 다음 JSON은 준비 자세를 사용한 합성 예시다. 실제 로그를 변환할 때는 이름으로 관절 순서를 맞춘다.

B 인식 기록에서 `valid=true`, `frame_id=base_link`, 좌표·yaw와 캡처 시각이 유효할 때 `center_xyz_m[:2]`를 `plane_xy_m`에, `yaw_rad`를 같은 이름의 필드에 사용한다. `stamp_s`는 에피소드 시작을 원점으로 바꿔 `captured_at_s`에 넣는다. 미검출은 `cube_detection: null`로 기록한다. 작업판에 놓인 큐브의 기준 평면과 카메라 보정은 실측 결과에 맞춰 팀이 확인한다. [B 인식 메시지](source_code/perception/README_PERCEPTION.md#공통-interface)

```json
{
  "episode_time_s": 0.10,
  "joint_position_rad": [-0.0000521229, -0.767110505, 1.51528516, 0.0, 0.0, 0.2],
  "joint_velocity_rad_s": [0, 0, 0, 0, 0, 0],
  "last_applied_target_rad": [-0.0000521229, -0.767110505, 1.51528516, 0.0, 0.0, 0.2],
  "cube_detection": {"plane_xy_m": [0.300, 0.000], "yaw_rad": 0.0, "captured_at_s": 0.05}
}
```

`cube_detection: null`이면 이 단일 프레임 미리보기에서 검출은 무효이고 경과 필드는 1이다. 시뮬레이션 정상 루프는 연속 샘플의 마지막 유효 시각을 기억한다. Dry-run은 모델 FK로 TCP를 계산하므로 팀의 실측 FK 및 TCP 오프셋과 비교한다. 결과 JSON에서 `hardware_output: false`, `physics_time_s: 0.0`, 33개 관측, 6개 Action 및 이름이 붙은 관절 목표를 확인한다.

팀원이 정규화된 관측을 직접 공급할 때는 `from pick_place_sac.inference import SACInference`로 가져와 `SACInference(policy_path).predict(obs33)`를 호출한다. 처음에 정책을 한 번 로드해 재사용한다. 오늘의 실물 측정은 관절 영점·부호·단위, TCP와 작업면 보정, 그리퍼 개도·전류, 명령 적용 응답과 시간 지터, 카메라 시각·가림 확인에 사용한다. 확인 학습 ZIP의 결과는 장치에 발행하지 않는다. [기존 실물 인계](POLICY_CONTROL_HANDOFF.md) · [팀 인터페이스](INTERFACE.md)
