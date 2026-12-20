# 최종 후보 정책 실물 연동 인터페이스 (`pick-place-obs33-action6-v1`)

B(Vision)와 C(실물 제어)가 A의 최종 후보 정책을 호출할 때 맞춰야 하는 입력, 출력, 주기와 Dry-run 절차다. 정책은 실물에서 측정할 수 있는 33개 값만 입력으로 받는다. 출력은 팔·손목·그리퍼의 6차원 행동이다. 큐브 정답 자세, 접촉력, 작업 단계는 입력에 들어가지 않는다. **시뮬레이션에서만 검증했다**(`hardware_validated=false`).

## 정책 묶음

| 폴더 | 내용 | 시뮬레이션 개발 30회 |
| --- | --- | --- |
| [`source_code/policies/sensor36_servo2_sac`](source_code/policies/sensor36_servo2_sac) | **최종 정책 (12/20 팀 확정).** 시뮬레이션·실물에 같은 묶음을 쓴다. 교사 v11gR(놓는 지점을 목표 반지름 방향으로 8.5 mm 앞에 둠, 접근·운반 높이 +10 mm) 시연 1500회 → 256×3 BC → DAgger 1회(300회) → BC → BC 정규화 SAC 10,000전이, C 데스크탑 학습 (SHA-256 `88cf0946…`, 원본 `sacr3b_s50121/policy_sac_10000`). **`xyz_reference: command` 필요.** 실물 8회 중 6회 성공(C 육안 판정) | 36030–36059 성공(C 평가): 실물 조건 **24**, 더 나쁜 조건 **22**, 지연 없음 **4** (servo_sac 10·10·3) |
| [`source_code/policies/sensor36_servo_sac`](source_code/policies/sensor36_servo_sac) | **직전 실물 시험 후보 (12/19).** 실측 서보 조건(관절별 지연·데드밴드·lift 처짐)을 무작위로 넣고 v11gP 교사 시연 → 256×3 BC → DAgger 1회 → BC → BC 정규화 SAC 20,000전이 (SHA-256 `59d2e571…`). **`xyz_reference: command` 필요**(아래 절). 중앙 3/3(두 조건) | 지연 없음 30/27/27/24/9/9/**5**, 실물 조건 30/29/29/29/23/20/**9** (v11g는 실물 조건 0/13) |
| [`source_code/policies/sensor36_v11g_sac`](source_code/policies/sensor36_v11g_sac) | **지연 없는 시뮬레이션 최종 후보 (12/10).** 실물 조건(서보 지연)에서는 roll 폭주로 0/13. 잡는 높이 11 mm 교사(v11g) 시연 → 256×3 BC → DAgger 1회 → BC → BC 정규화 SAC 25,000전이 (SHA-256 `230880a9…`). 중앙 3/3, 행동 잡음 0.02 19/30 | 30/30/30/30/29/28/**23** (36030–36059: **19**, 36060–36089: **19**) |
| [`source_code/policies/sensor36_widedag_sac`](source_code/policies/sensor36_widedag_sac) | 직전 후보 (12/9 밤). wide_sac에서 DAgger 1회 더 → 256×3 BC → BC 정규화 SAC 25,000전이 (SHA-256 `d73c78b2…`). 중앙 3/3 | 30/28/28/28/25/20/**20** (36030–36059: **16**, 36060–36089: **18**) |
| [`source_code/policies/sensor36_wide_sac`](source_code/policies/sensor36_wide_sac) | 직전 후보 (12/9 저녁). 같은 데이터로 actor를 256×3으로 넓힌 BC → BC 정규화 SAC 30,000전이 (SHA-256 `3edbe892…`). 중앙 3/3 | 30/29/29/26/18/16/**14** (36030–36059: **15**, 36060–36089: **13**) |
| [`source_code/policies/sensor36_dagger_sac`](source_code/policies/sensor36_dagger_sac) | 직전 후보 (12/9 낮). 참조 제어기 시연 BC → DAgger → BC 정규화 SAC 30,000전이 (SHA-256 `ec82adc3…`). 중앙 3/3 | 30/29/29/16/12/12/**4** (36030–36059: **5**) |
| [`source_code/policies/sensor36_final`](source_code/policies/sensor36_final) | 이전 후보 (12/5). BC + BC 정규화 SAC 10,000전이 (SHA-256 `e91fa58e…`). 중앙 1/3 | 24/17/6/5/3/3/**3** (36030–36059: **2**) |
| [`source_code/policies/sensor36_bc4000`](source_code/policies/sensor36_bc4000) | 비교 기준. BC만 (SHA-256 `34ec2c7d…`) | 24/14/7/3/2/2/**2** |

모든 묶음은 입출력 계약과 `calibration.json`이 같다. `policy_control.yaml`은 `sensor36_servo_sac`·`sensor36_servo2_sac`만 `xyz_reference: command` 한 줄이 다르고 나머지는 같다(`sensor36_wide_sac`은 신경망만 커졌고 추론 p95 약 1 ms). **공식 시뮬레이션 조건 (12/19 팀 결정):** 실측 서보 모델 `0.04:6:0:1.3:1`(C 12/19 측정, 서보 P 32)로 고정한다. `sim_video --official`이 자동으로 쓴다. 실물 서보 게인을 바꾸면 이 조건이 실물과 어긋나므로 바꾸지 않는다. 두 servo 묶음은 `source_code/policies/.gitattributes`로 줄바꿈 변환을 끈다: `run.json`의 `control_sha256`이 Git에 저장된 LF 파일의 해시라서, Windows에서 CRLF로 바뀌면 묶음 검사가 실패한다. 실물에서 바꿀 때는 폴더 경로만 바꾸면 된다.

각 폴더에 `policy.zip`, `policy_control.yaml`(제어 설정), `run.json`(정책·설정 해시, 관절 범위, 작업공간, 40 ms 주기), `calibration.json`(시뮬레이션 보상용)이 있다. 실물 보정값이 달라지면 새 폴더를 만들고 기존 묶음은 고치지 않는다.

## 호출 방법

```python
from pick_place_sac.policy_adapter import PolicyAdapter

policy = PolicyAdapter("source_code/policies/sensor36_v11g_sac/policy.zip")   # kind == "sensor36"
policy.reset()                     # 준비 자세에서 시도를 시작할 때 한 번 (필수)
action6 = policy.predict(obs33)    # 40 ms마다 한 번, float32[6] ∈ [-1, 1]
```

- `predict`는 33개 유한값, 범위 [−1, 1]이 아니면 `ValueError`를 낸다.
- 명령을 보내지 않는 주기(안전 정지 등)에도 `predict`를 건너뛰면 내부의 검출 경과 시간이 실제보다 짧아진다. 긴 정지 뒤에는 준비 자세로 돌아가 `reset()` 후 다시 시작한다.

## 입력 obs33

`pick_place_sac/observation.py`의 `PolicyObservation.build`가 만든다. 정규화는 `2(x−low)/(high−low)−1`이고 마지막에 [−1, 1]로 자른다.

| 인덱스 | 값 | 출처 | 정규화 |
| --- | --- | --- | --- |
| 0–5 | 관절 위치 (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper) | C `/real/joint_states` | `run.json`의 관절 범위 |
| 6–11 | 관절 속도 | C | ÷ 8 rad/s |
| 12–17 | 마지막으로 적용한 관절 목표 | C `/robot/applied_joint_targets` | 관절 범위 |
| 18–20 | TCP XYZ (`base_link`) | C `/ee_pose` 또는 FK | 작업공간 X 0.18–0.42, Y −0.12–0.12, Z 0.006–0.12 m |
| 21–23 | **접근축 = `/ee_pose` 자세의 z축** (`base_link`, 단위 벡터) | C | 없음 |
| 24–27 | 큐브 X, Y, sin 4yaw, cos 4yaw (무효면 0) | B | XY는 작업공간 |
| 28–29 | 목표 XY (0.390, 0.000) | 고정 | 작업공간 |
| 30 | 검출 유효 (0/1) | B | — |
| 31 | 마지막 유효 검출 후 경과 ÷ 0.3 s | B·C | — |
| 32 | 남은 시간 (30 s − t) ÷ 30 s | C | — |

- 접근축: 시뮬레이션 EE 프레임은 과제 FK(`/ee_pose`) 프레임을 일정하게 회전한 것이다(무작위 자세에서 오차 1e−5). 정책이 학습한 접근축은 `/ee_pose` 회전행렬의 **세 번째 열**이다. `policy_adapter.policy_approach_axis(quaternion_xyzw)`가 이를 계산한다.
- 정책 내부(`sensor36`)는 이 33개 값만으로 마지막 유효 검출 위치·그 시점의 TCP·경과 시간을 기억한다. 그래서 **시험마다 `reset()`**, **40 ms마다 `predict()` 한 번**이 필요하다.
- 카메라: 0.1 s마다 한 번 검출을 읽는다. 마지막 유효 검출이 0.3 s 이상 지나면 무효(0)다. 큐브 XY는 `base_link` 기준, 큐브 중심 높이 평면이다. yaw는 rad이며 90° 대칭이라 4배각으로 들어간다.

## 출력 action6

40 ms 주기 기준 값이다. 제어 설정의 기준 주기 25 ms 값에 40/25를 곱했다.

| 인덱스 | 의미 | −1 ↔ +1 |
| --- | --- | --- |
| 0–2 | TCP 목표 변위 ΔX, ΔY, ΔZ | ±12.8, ±12.8, ±8.0 mm/주기 (측정 TCP 기준, 작업공간으로 자름) |
| 3 | Δwrist_roll | ±0.128 rad/주기 |
| 4 | Δwrist_flex | ±0.16 rad/주기 |
| 5 | 그리퍼 절대 목표 | 0.055 rad(닫힘) ↔ 0.55 rad(열림), 주기당 변화 ±0.128 rad |

행동의 순서와 의미는 기존 6차원 계약과 같다. 관절 목표는 IK로 계산한다. 정책의 최종 행동에 규칙 기반 보정이나 FSM은 개입하지 않는다.

### XYZ 기준점 변경 (12/19 결정, 재학습 정책부터 적용)

- **변경:** XYZ 증분의 기준점을 "측정 TCP"에서 "직전에 적용(전송)한 관절 목표의 FK TCP"로 바꾼다. 제어 설정에 `xyz_reference: command`가 있는 정책 묶음에만 적용한다. 이 키가 없거나 `measured`인 정책(`sensor36_v11g_sac`까지 전부)은 기존대로 측정 TCP 기준이다.
- **이유 (실물 12/19, C 측정):** shoulder_lift가 목표보다 약 0.09 rad 덜 올라간 채 멈춘다(TCP 약 20 mm 낮음). 측정 TCP 기준이면 매 주기 "처진 위치 + 증분"을 다시 목표로 삼고 거기서 또 처지므로, TCP가 계속 내려간다. 시뮬레이션에서는 lift가 0.02 rad만 처져도, ΔZ를 최대로 내도 작업판까지 내려갔다. 적용 목표 기준이면 처짐이 고정 오차로만 남고, 정책은 실측 TCP로 그 오차를 보고 고친다. 0.2초 지연에서 측정 TCP 기준일 때 생기는 이동 속도 저하(약 1/5)도 없어진다.
- **C 어댑터 변경:** `real_robot_ik.preview_target(action, measured_xyz, previous_target, …)`에 넘기는 기준점을 `measured_xyz` 대신 `tcp_pose(previous_target)`의 위치로 바꾼다(정책 묶음의 `xyz_reference`가 `command`일 때). 관측 33차원은 바꾸지 않는다. q·qvel·TCP·접근축은 실측값 그대로, command(12–17)는 방금 보낸 목표다.
- **안전:** 목표가 실측과 떨어져 쌓일 수 있다(예: 작업판에 막힌 채 계속 내려가는 명령). 작업공간 Z 하한(6 mm)과 C의 안전 평면은 목표에 그대로 걸린다. 목표와 실측 TCP의 차이가 일정 값(예: 30 mm)을 넘으면 정지하는 검사를 C 안전 장치에 두기를 권한다.

## ROS 2 후보 출력과 기록 재생

40 ms 실행은 `ros_policy_candidate stream --bundle <경로>`를 사용한다. `--prepare`를 지정하면 준비 자세에 도달한 뒤 같은 루프에서 SAC를 시작한다. `--actions <JSON>`은 직접 Action 입력으로 같은 매핑과 IK를 사용한다. `--execute`를 지정하면 Week9 토크 서비스를 호출하고, `/joint_targets`로 목표를 보내며, 종료 시 `/robot/hold`로 마지막 적용 목표를 유지한다. 최종 로그에 Jetson 최초 정지 사유와 유지 확인 결과가 남는다. [실행 명령](REAL_ROBOT_CHECKLIST.md#8-40-ms-연속-정책-제어)

준비 경로는 관절 한계, 작업판에 대한 팔 링크·집게 형상 간섭을 검사한다. 실물 준비와 Jetson은 기본으로 Week9 기반 MuJoCo 모델의 작업판 상면을 사용한다. 설치별로 확인한 높이가 있으면 `source_code/pick_place_config.yaml`의 `robot.worktable_z_mm`에 지정한다. 직접 경로에 작업판 간섭이 있으면 고정 중간 자세를 거치는 두 구간을 검사한다. `--prepare`는 실측 관절값과 적용 목표로 준비 자세 도달을 확인한 뒤 SAC로 전환한다. [ROS 2 관절 목표 형식](INTERFACE.md)

이전 목표 관측, 손목 증분과 IK 초기값은 `/robot/applied_joint_targets`를 사용한다. 제어 YAML에 `xyz_reference: command`가 있으면 관측은 실측값을 쓰고 XYZ 증분만 적용 목표의 TCP에 더한다(A의 새 정책). 집게 각도는 시뮬레이션 눈금으로 바꿔 넣는다(큐브를 쥔 각도: 실물 0.120 → 시뮬레이션 0.058 rad). 이 키가 없는 기존 정책의 `stream --bundle`은 서보 지연의 임시 대책으로 관절·TCP 관측과 XYZ 증분의 기준에 적용 목표와 그 FK를 쓴다. `--actions`의 XYZ 증분은 실측 TCP에 더한다. 로그에는 실측 관절과 TCP를 남긴다. 실물 스트림은 40 ms마다 새 목표를 계산한다. Jetson은 고정 40 ms 타이머에서 최신 목표에 Week9 관절별 속도 상한을 한 번 적용한다. TCP Z 6 mm는 요청 목표 클리핑과 관측 정규화에 사용한다. 실제 하강 차단에는 실측 작업판에 대한 TCP 및 턱 여유를 사용한다.

`pick_place_sac.ros_policy_candidate`는 40 ms Sensor36 정책 묶음을 사용한다. `/real/joint_states`와 `/robot/applied_joint_targets`는 `sensor_msgs/msg/JointState`, `/pickplace/cube`는 `std_msgs/msg/String`이다. 관절 위치와 같은 샘플에서 `base_link` TCP를 계산한다. `--publish-candidates`로 선택하는 `/pickplace/policy_candidate`는 `std_msgs/msg/String` JSON 후보 토픽이다. 기본 출력은 표준 출력의 JSONL이다.

MuJoCo와 미리보기는 원본 YAML의 `timing.rate_reference_period_s`로 주기별 증분을 계산한다. 25 ms 프로필의 증분에는 40 ms에서 `1.6`을 곱한다. 기준 주기 키가 없는 이전 프로필은 기존 주기당 값을 사용한다. 양쪽 모두 작업공간·관절 한계 내에서 IK와 백트래킹을 계산한다. IK가 해를 찾지 못하면 시뮬레이션과 실물 스트림은 팔·손목 적용 목표를 유지하고 정책의 그리퍼 목표를 처리한다. 관찰용 ROS 후보 모드는 해당 주기를 차단한다. YAML 해시 검증은 LF/CRLF 변환을 허용하며 정책 ZIP 해시는 바이트 단위로 비교한다.

다음 명령은 `source_code`에서 실행한다. 실물 후보 모드는 실습 ROS 2 환경을 source한 터미널과 `rclpy`를 불러올 수 있는 정책 Python 환경이 필요하다. 정지한 준비 자세에서 프로세스를 시작하면 정책 센서 기억을 한 번 초기화한다. `<...>`는 실제 파일이나 경로로 바꾼다.

```bash
python3 -B -m pick_place_sac.ros_policy_candidate live \
  --bundle <40ms-sensor36-bundle> --duration 10 > live_candidates.jsonl

python3 -B -m pick_place_sac.ros_policy_candidate replay \
  --bundle <40ms-sensor36-bundle> --feedback feedback.jsonl \
  --vision vision.jsonl > replay_candidates.jsonl
```

화면에 후보를 구독할 경우 `live`에 `--publish-candidates`를 추가하고 `ros2 topic echo /pickplace/policy_candidate std_msgs/msg/String`으로 확인한다. 적용 목표 피드백이 없는 정지 센서 점검에서는 `--assume-stationary-hold`를 선택할 수 있다. 이때 이전 목표 입력의 출처는 `assumed_stationary_hold`로 기록한다.

- `feedback.jsonl`은 `pick_place_sac.record_robot_feedback`의 형식을 사용한다. `vision.jsonl`은 `/pickplace/cube` JSON을 한 줄에 하나씩 넣으며, 수신 시각 `received_ros_ns`가 있으면 이를 사용한다. 이 필드가 없으면 재생에서 촬영 시각을 수신 시각으로 가정한다. `/ee_pose` 기록은 기존 비교용으로 보존하고 후보 노드는 같은 관절 샘플에서 TCP를 계산한다.
- 각 후보 줄에 실제 타이머 간격, 관절·큐브 데이터 나이와 전송 지연, 추론·IK 시간, 차단 사유를 기록한다. 관절 상태는 200 ms, 적용 목표는 250 ms를 기준으로 확인한다. 무효·오래된 카메라 결과는 학습 때 사용한 검출 유효성·경과 시간 입력으로 반영한다. ROS 시계가 역행하면 프로세스를 다시 시작해 시간과 관측 상태를 초기화한다.
- 현장에서는 PC·Jetson 시계와 QoS, 40 ms 타이머 지터, 관절 갱신·속도 차분 품질, 적용 목표 피드백, 실측 FK와 작업공간, 속도·그리퍼 한계를 확인한다. 현재 추론 시간과 후보 생성 검증은 로컬·기록 재생 결과다.

## Dry-run 절차 (명령 미발행)

```powershell
# source_code에서. 시뮬레이션 일치 검사와 C 형식 기록 재생(새 폴더에 저장)
python -B -m pick_place_sac.policy_adapter check --policy policies/sensor36_v11g_sac/policy.zip --names final --control policies/sensor36_v11g_sac/policy_control.yaml --calibration policies/sensor36_v11g_sac/calibration.json --out outputs/adapter_check_final --seeds 22101 22102 22103 --steps 400
```

```python
from pick_place_sac.policy_adapter import PolicyRobotDryRun
from pick_place_sac.real_robot_feedback import aligned_feedback, read_jsonl

runner = PolicyRobotDryRun("source_code/policies/sensor36_v11g_sac", period_s=0.04, vision_records=vision_rows)
runner.reset()
for frame in aligned_feedback(read_jsonl(open("feedback.jsonl"))):
    print(runner.preview(frame))      # hardware_output=False, action·IK 후보·차단 사유
```

`PolicyRobotDryRun`은 C의 `RobotDryRun`을 수정하지 않고 상속한다. 다른 점은 정책 묶음 로딩, 접근축 변환, `reset()` 세 가지다.

최종 후보 검증 결과(Seed 22101–22103, 각 400프레임, 시뮬레이션이 만든 C 형식 기록):

| 항목 | 결과 |
| --- | --- |
| 어댑터 vs 학습·평가 로더 행동 / `reset()` 후 반복 | 차이 0 / 0 |
| 기록 피드백 → C의 `PolicyObservation`·B 검출 재생 → obs33 → 행동 | 차이 0 |
| C `RobotDryRun` 정책 호출 | 1,156/1,200 프레임 |
| C 안전 차단 | 측정 관절 한계 44 프레임 |
| 추론 시간 p95 | 0.5–0.7 ms |

## C와 확인할 사항

1. **접근축.** `RobotDryRun.preview`는 쿼터니언의 x축을 관측 21–23에 넣는다. 정책은 z축(`policy_approach_axis`)으로 학습했다. x축을 넣으면 관측 최대 차이 1.41이 생긴다.
2. **`reset()` 호출 시점.** 준비 자세에서 시작 신호 직전에 한 번 호출한다.
3. **관절 속도.** 시뮬레이션은 드라이버 설정값 `[0.35,0.35,0.35,0.45,0.55,0.60] rad/s`를 잠정 적용한다. 실제 속도와 명령→움직임 지연을 측정해 A에 전달한다.
4. **차단 프레임.** 실물 스트림은 파지 높이에서 실측 작업판 여유를 검사한다. 관절이나 TCP의 나머지 작업공간 한계로 차단될 때는 `measured_joint_outside_limits`, `tcp_outside_workspace` 등의 사유를 기록한다.
5. **IK 수용 기준.** C 미리보기 IK는 잔차 1 mm 초과를 거부한다. 거부 빈도를 기록한다.
6. **주기·지연.** 측정값을 `policy_control.yaml`의 `measured_hardware_period_s`, `measured_hardware_latency_s`에 기록할 수 있게 전달한다.

## 실물 첫 정책 시험 전 확인 (12/10, A 시뮬레이션 점검 기준)

`feature/jimin`(c1ca1cd) 코드로 최종 후보를 다시 평가했다. 개발 36000의 33회가 main 코드와 회차별로 같다(성공 여부·시간·스텝, 23/30). A·B·C 연결은 코드상 `feature/jimin`에 모두 있다: `perception.vision_node` → `/pickplace/cube` → `pick_place_sac.ros_policy_candidate stream --bundle …` → Jetson `arm_io_feedback --policy-control`.

1. **정책 폴더.** `REAL_ROBOT_CHECKLIST.md` 8절의 `--bundle policies/sensor36_final`은 12/5 정책(개발 3/30)이다. 최종 후보는 `--bundle policies/sensor36_v11g_sac`다. 제어 YAML은 모든 묶음이 같다.
2. **시작 자세.** 정책은 우리 준비 자세(수업 Week12 `config.yaml`의 `initial_qpos`. 과제 1.2는 "빈 그리퍼로 물체와 접촉하지 않은 준비 자세"만 정하고 관절값은 정하지 않는다)에서만 학습했다: 관절 `[0.0, -0.767, 1.515, 0.0, 0.0]` rad(shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll), 그리퍼 0.2 rad, 시뮬레이션 TCP 약 `[225, 0, 15]` mm. 체크리스트의 실측 TCP `[160, -41, 57]` mm는 다른 자세다. 작업공간 진입은 X만 맞추므로, 정책 시작 전에 관절을 준비 자세로 옮긴다(토크 OFF에서 손으로 맞춘 뒤 `/real/joint_states` 확인, 또는 Week9 `/joint_targets`로 이동). 같은 관절값에서 실측 TCP가 위 값과 맞는지로 영점·TCP 보정을 확인한다. 시뮬레이션에서 5관절에 ±0.02 rad 무작위 오차를 주면 개발 36000 성공이 23 → 18, ±0.05 rad면 17(중앙 1/3), ±0.10 rad면 11이다. 관절마다 약 0.02 rad(약 13틱) 안으로 맞추고, 손보다 드라이버 명령으로 옮기는 편이 낫다.
3. **B 설정.** `vision_node`는 `--calibration`(실험실 보정 파일)이 필수다. 기본 `perception/config/vision.json`은 시뮬레이션 초록 큐브 색 범위다. 실물 큐브용 `vision_real.json`은 `feature/perception-real-camera`(9503983)에만 있으므로 `--settings`로 지정하거나 병합한다.
4. **지연과 서보 데드밴드에 민감하다 (시뮬레이션, 가정 크기).** 개발 36000 성공: 기준 23, 명령 지연 40 ms 9(36030: 19 → 12), 80 ms 13, 서보 데드밴드 2틱 3, 5틱 0. 검출 XY 잡음 2 mm·편향 3 mm·yaw 잡음 3°는 19–21로 영향이 작다. 실패는 운반까지 되고 목표 밖(1–17 mm)에 놓는 경우다. 실물에서 **명령→움직임 지연**과 **관절별 최소 이동량(데드밴드, 틱)**을 측정해 A에 전달한다.
5. **추종 감시 기준과 서보 정밀도.** `diagnostic_protocol.py`의 도달 판정 0.002 rad(약 1.3틱), 정체 판정 0.004 rad·0.75 s, 오차 증가 0.2 s, heartbeat·피드백·토큰 0.2–0.25 s는 서보가 1–2틱 앞에서 멈추거나 네트워크가 잠깐 늦으면 토크를 끌 수 있다(가설: 손목 roll 5틱 시험의 타임아웃과 맞는다). 4의 측정값보다 넉넉하게 정한다.
6. **기록.** 첫 시험의 목표는 성공보다 기록이다. 정책 입력 obs33, 출력 action6, 요청·전송·실측 관절, 큐브 검출을 시도마다 저장해 A에 전달하면 시뮬레이션에서 그대로 재생해 차이를 분석한다.

**12/11 갱신 (C의 12/10 저녁 커밋 기준).** 1번은 반영됐다(묶음 경로 `sensor36_v11g_sac`). 2번은 `ros_policy_candidate stream --prepare`가 정책 시작 전에 준비 자세로 옮긴다(허용 0.02 rad, 8초 제한). `REAL_ROBOT_CHECKLIST.md` 8절의 실행 명령에는 아직 `--prepare`가 없다. 5번의 `diagnostic_protocol.py`는 삭제됐고, 남은 감시는 0.5초 통신 끊김 정지다. 새로 생긴 `--worktable-z-mm` 안전 평면은 여유를 0 이하로 둬야 한다: 시뮬레이션에서 잡을 때 집게 최저점이 작업대 위 0.1–4.5 mm(보통 약 1 mm)라, 양의 여유는 모든 잡기를 막는다. 6번 기록에는 큐브 검출(`/pickplace/cube`)도 넣는다(예: `ros2 bag record /pickplace/cube /real/joint_states /joint_targets`). 실물 첫 연결에서 나온 작업대 높이 차이(약 77 mm)는 C FK와 MuJoCo FK가 같아 계산 문제가 아니다. 확인 방법은 [A 진행 기록](docs/progress/A_PROGRESS_LOG.md)의 12/11 항목에 있다.

이전 후보 정책(33D 학생 GRU)의 연동·강건성 평가는 [A 진행 기록](docs/progress/A_PROGRESS_LOG.md)에 있다.
