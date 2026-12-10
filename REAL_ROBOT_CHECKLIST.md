# 7조 Pick-and-place 실물 시험 체크리스트

대상은 **2026-12-01(KST) 실물 점검**이다. 아래 각도, 위치, 간격은 MuJoCo에서 얻은 후보와 측정값이다. 실물 영점, 액추에이터 피드백, 힘 제한 및 안전 작업공간은 아직 검증되지 않았다. 담당자가 보정하고 실험실 안전 절차와 승인된 한계를 확인한 뒤 다음 순서로 진행한다.

## 1. 전원 인가 전과 첫 움직임

- [ ] 로봇과 작업판이 고정돼 있고 케이블·공구·카메라가 가동 영역 밖에 있는지 확인한다. 조작자와 정지 담당자를 정하고 장비의 정지·전원 차단 위치 및 동작을 확인한다. 암을 움직이는 동안 사람의 손을 작업영역에 넣지 않는다.
- [ ] 담당자가 관절별 안전 제한, 속도·가속도, 그리퍼 전류·힘 제한을 설정한다. 통신 끊김·오래된 상태·IK 실패 시 안전하게 보류하거나 정지하는지 빈 손에서 확인한다. 재구동은 원인을 확인하고 준비 상태로 복귀한 뒤 진행한다.
- [ ] 기존 실습 절차로 관절 이름·영점·양의 회전 방향과 읽기 단위를 확인한다. 작은 명령으로 어깨, 팔꿈치, 손목, 그리퍼의 제어기와 피드백을 대조한다. 시뮬레이션에서 그리퍼 관절각 증가가 열림이었으므로 실물에서도 작은 변화부터 방향을 확인한다.
- [ ] 빈 손으로 개폐할 때 명령각, 실제 각도, 같은 깊이의 턱 간격, 자체 간섭을 기록한다. 큐브를 쓰는 조건에서는 승인된 힘·전류 한계 안에서 파지 전후의 각도 정체, 전류 또는 가용한 피드백을 비교한다. 전체 끝단 및 강한 폐쇄 명령을 처음부터 실물에 적용하지 않는다.

장비가 SO-101 호환인 경우 관절 위치 기준은 담당 장비의 보정 절차와 대조한다. [LeRobot SO-101 공식 보정 문서](https://huggingface.co/docs/lerobot/en/so101#calibrate)

## 2. 기준좌표, TCP와 도달 범위

- [ ] 작업판을 기준으로 `base_link` 원점·+X·+Y와 작업면 높이를 계측한다. 인쇄 기준점 `(0.270, 0.000) m`을 베이스 원점으로 쓰지 않는다. 목표 중심과 50 × 50 mm 테두리를 실측한다.
- [ ] 실물 FK의 TCP 원점과 TCP 축을 팀원과 지정한다. 보정된 표식이나 측정 지그를 두고 안전한 여러 자세에서 FK와 실측 위치를 대조한다. 그리퍼 양쪽 접촉 면의 중점을 동일한 파지 깊이에서 측정해 TCP→파지점의 위치·방향 오프셋을 기록한다. 개도 또는 손목 각도에 따른 차이도 남긴다.
- [ ] 정지 자세에서 그리퍼 하단과 작업판 여유를 확인한다. 빈 손으로 준비 → 파지 상공 → 파지 높이 → 운반 높이 → 목표 상공 → 하강 → 개방·후퇴의 구간을 저속으로 나눠 확인한다. 목표 `(0.390, 0.000) m` 주변에서는 각 구간의 손목·앞팔·고정 프레임 가동 여유와 관절 한계를 기록한다.
- [ ] 절대 Z 수치는 현장 작업면 높이와 TCP 보정값으로 다시 계산한다. 손목 포화, 실제 목표 오차, 흔들림, 반복 충돌, 비정상 소리 또는 전류가 나오면 해당 구간을 중단한다.

## 3. 시뮬레이션 후보와 실물 시험 순서

| 항목 | 시뮬레이션 측정·후보 |
| --- | --- |
| 시작 및 개폐 | 준비 `0.20 rad`, 접근용 개방 `0.25 rad`, 파지 `0.075 rad`. 리프트 이후 운반 구간의 파지 후보는 `0.055 rad`다. 실제 힘·전류와 턱 간격을 보정하기 전에는 이 각도를 직접 복사하지 않는다. |
| 중앙 파지·리프트 | 큐브 `(0.285, 0.000) m`, yaw 0°. 집는 방향의 후방 약 14 mm, `gripperframe` 절대 Z `0.010 m` 및 리프트 Z `0.055 m`. 중앙 접근·파지·리프트 flex 명령 `1.55/1.313/1.618 rad`, roll `0.047 rad`. |
| 운반 waypoint | 중앙 `(0.321, 0, 0.058) → (0.350, 0, 0.056) → (0.373, 0, 0.055)` m. flex 명령은 `1.57 → 1.48 → 1.33 rad`, roll은 중앙에서 `0.047 rad`. 끝점에 가까울수록 손목과 큐브가 기울었다. |
| 하강·해제 | 진단 하강은 TCP Z `0.009 m` 목표를 향해 접근하다가 큐브 바닥 지지에 도달하면 하강을 멈춘다. 현장에서는 확보한 피드백과 높이 제한을 사용한다. 해제 명령 `0.55 rad`, 위치 도달 후보 `≥ 0.54 rad` 및 로봇 접촉 없음이 시뮬레이션 조건이다. 후퇴는 먼저 Z를 올린다. |

1. 빈 손 경로와 정지 절차를 확인하고 중앙 큐브 yaw 0°에서 접근·개폐까지만 저속 점검한다.
2. 중앙 큐브를 파지해 짧게 리프트하고 정지 상태에서 미끄러짐과 파지 신호를 기록한다. 이후 운반 중 손목 변경과 미끄러짐을 구간별로 본다. 대각 배치는 진단에서도 접촉 손실이 있었으므로 중앙 과정이 확인된 뒤 진행한다.
3. 작업판 지지, 완전 해제, 후퇴, 네 밑면 꼭짓점의 포함 여부를 확인한다. 개방 전후 및 로봇 후퇴 뒤 큐브 XY/yaw를 나누어 기록한다. 공식 조건은 해제 후 영역 내 2초 연속 유지와 전체 30초 이내다. [교수님 요구사항](docs/TERM_PROJECT.pdf)

## 4. 역할별 합의

- **카메라·yaw 인식** · 카메라 고정 위치와 시야, 캘리브레이션 표식과 Z 기준, yaw 영점·부호·정사각형 대칭, 검출 시각·신뢰도, 가려짐·재검출 때 FK 추정 사용 조건.
- **단계 제어·IK** · 공통 TCP, 로봇 명령과 관절 피드백 포맷, 실제 파지·해제 신호, 손목 연속 경로 및 하강 제한, 단계별 보류·중단·복구 조건, `/target_pose`, `/gripper_open`, `/joint_states` 매핑.
- **Observation 및 Action** · 28차원 초안의 필드·정규화·누락 데이터 표현, base_link ΔXYZ의 이동 스케일·주기, 손목·그리퍼 명령 합성 우선순위. 실물에서 얻을 수 없는 시뮬레이션 정답 접촉 및 꼭짓점은 평가 경로에서 사용한다. [인터페이스 초안](INTERFACE.md) · [7조 계획서](<docs/7조_텀프로젝트_계획서 (1).pdf>)

## 5. 팀 공유 자료

- [중앙 전체 동작 MP4](source_code/outputs/pick_place/full_diagnostics/central.mp4)와 [중앙 해제 Top](source_code/outputs/pick_place/full_diagnostics/central-release-top_view.png). 같은 폴더의 `central-approach`, `central-grasp`, `central-lift`, `central-carry`, `central-lower`, `central-release` 접두사에 두 카메라 PNG가 있다.
- [배치별 결과](source_code/outputs/pick_place/full_diagnostics/summary.csv), [빈 손 경로](source_code/outputs/pick_place/full_diagnostics/empty-path.csv), [목표 IK](source_code/outputs/pick_place/full_diagnostics/goal-ik.csv), [중앙 운반·유지 트레이스](source_code/outputs/pick_place/full_diagnostics/central-placement.csv), [개폐 간격](source_code/outputs/pick_place/grasp_diagnostics/gripper_sweep.csv).
- [진단 CLI](source_code/pick_place_sac/diagnose_place.py)와 [성공 판정 코드](source_code/pick_place_sac/success.py). 실물 제어기에는 승인한 보정값과 인터페이스만 전달한다.

## 6. 정책 없는 ROS 2 단일 Action 진단

`pick_place_sac.robot_action_diagnostic`는 SAC 모델을 로드하지 않고 40 ms Action 변환을 검증한다. `--action` 순서는 `[ΔX, ΔY, ΔZ, Δroll, Δflex, 그리퍼 절대 목표]`이며 각 성분은 `[-1, 1]`이다. `--xyz`는 손목과 그리퍼를 유지하고, `--wrist-roll`, `--wrist-flex`, `--gripper open|close`는 선택한 관절만 바꾼다. XYZ는 IK와 각속도 제한 후 TCP 후보의 실제 방향을 확인한다. 그리퍼 Action `0`은 YAML 범위 중간값이다. 그리퍼를 유지하려면 독립 시험 옵션을 사용한다.

| 인터페이스 | 메시지 | 용도 |
| --- | --- | --- |
| `/real/joint_states` | `sensor_msgs/msg/JointState` | 엔코더 측정 위치 |
| `/robot/applied_joint_targets` | `sensor_msgs/msg/JointState` | 버스로 전송한 목표. 빈 `position`은 이전 목표의 무효 표시 |
| `/joint_targets` | `sensor_msgs/msg/JointState` | 기존 9주차 드라이버 명령. 진단 모드에서는 입력을 무시함 |
| `/robot/diagnostic_joint_targets` | `sensor_msgs/msg/JointState` | 승인된 1회 진단 목표. `header.frame_id`에 Jetson이 발급한 일회용 토큰을 넣음 |
| `/robot/diagnostic_heartbeat` | `std_msgs/msg/Header` | 목표 수락 이후 PC 생존 신호. `frame_id`에 새 일회용 토큰을 넣음 |
| `/robot/diagnostic_status` | `std_msgs/msg/String` | Jetson 동작 상태, 정지 원인, 토크 해제 확인과 설정 해시(JSON) |
| `/robot/set_torque` | `std_srvs/srv/SetBool` | 시험 담당자의 사전 토크 활성화와 수동 해제 |

관절 순서는 `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`다. `JointState.name`과 `position`에는 여섯 관절명과 절대 각도(rad)를 넣는다. TCP 출력의 단위는 `base_link` 기준 m다.

### 6.1 오프라인 후보 검토

`source_code`에서 다음을 실행한다. 예시 각도는 계산 확인용이다. 실제 시험 후보는 현장 준비 자세를 읽어서 다시 확인한다.

```bash
python3 -B -m pick_place_sac.robot_action_diagnostic \
  --joint-rad 0 -0.7671 1.5153 0 0 0.2 --xyz 0 0 0.2
```

`--xyz 0 0 0.2` 자리에 `--wrist-roll 0.1`, `--wrist-flex -0.1`, `--gripper open`, `--gripper close`, `--action 0 0 0.2 0 0 0`을 각각 넣어 확인할 수 있다. JSON의 `joint_delta_rad`, `start_tcp_xyz_m`, `candidate_tcp_xyz_m`, `hardware_output`을 확인한다.

### 6.2 Jetson 시작과 PC 상태 조회

장비 담당자는 큐브와 공구를 치우고, 그리퍼 개폐 범위와 손목 주변을 비운다. 토크 해제 시 팔이 처져도 작업판·사람에 닿지 않도록 기계적으로 지지하고, 독립적인 비상 정지 수단을 담당자 손에 둔다. 같은 조의 ROS Domain ID와 RMW를 사용한다. 이 진단은 PC·Jetson의 절대 시각을 비교하지 않으므로 시계 동기화 없이 사용할 수 있다. 직렬 포트는 진단 드라이버 하나만 연다. PC와 Jetson에는 같은 버전의 프로젝트 코드를 사용한다.

**Jetson**에서 설치된 9주차 워크스페이스를 적용한 후 프로젝트 `source_code`에서 실행한다. 시작 시 드라이버가 토크를 해제하고 각 서보의 토크 레지스터를 조회한다.

```bash
source ~/ros2_base/install/setup.bash
source ~/week9/install/setup.bash
export ROS_DOMAIN_ID='<조별 ID>' ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 -B -m pick_place_sac.arm_io_feedback --diagnostic
```

**PC/WSL**에서 다음을 확인한다. 두 장비에서 같은 제어 YAML을 사용한다. 다른 프로필을 쓰려면 Jetson은 `--diagnostic-control`, PC는 `--control`에 같은 파일을 지정한다.

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID='<조별 ID>' ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 node list --no-daemon
ros2 topic echo --once /real/joint_states sensor_msgs/msg/JointState
ros2 topic info /robot/diagnostic_joint_targets --verbose
ros2 topic echo --once /robot/diagnostic_status std_msgs/msg/String
# 프로젝트 source_code에서, 상태만 읽어 후보 계산
python3 -B -m pick_place_sac.robot_action_diagnostic --live --xyz 0 0 0.2
```

진단 상태 `disarmed`, 여섯 관절명과 유한한 측정값, 진단 목표의 유일한 수신자 `arm_io`를 확인한다. 정지 상태에서 적용 목표가 없으면 Dry-run은 측정 위치를 기준값으로 사용하고 `measured_preview`로 표기한다. 토크를 켜기 전에 후보의 방향과 TCP 이동량을 확인한다.

### 6.3 담당자 승인 후 저속 빈손 1회 시험

처음에는 여유가 확인된 방향의 작은 이동으로 시작한다. 아래 명령은 현장에서 상태 조회와 사전 점검을 마친 담당자가 한 회씩 실행한다.

1. **Jetson의 별도 터미널**에서 같은 ROS 환경을 적용하고 `/robot/set_torque`에 `true`를 요청한다. 성공 응답과 진단 상태 `armed`를 확인한다. 드라이버는 현재 자세를 목표로 기록한 뒤 토크를 켠다.
   ```bash
   ros2 service call /robot/set_torque std_srvs/srv/SetBool '{data: true}'
   ```
2. **PC의 `source_code`**에서 앞서 확인한 후보를 `--execute`로 한 번 승인한다. 예시는 그리퍼·손목을 유지한 작은 +Z 요청이다.
   ```bash
   python3 -B -m pick_place_sac.robot_action_diagnostic --live --xyz 0 0 0.2 --execute
   ```
   CLI는 `armed` 상태와 최신 피드백을 받으면 목표를 바로 발행한다. Jetson이 첫 목표를 수락하면서 통신 watchdog을 시작하므로 목표 발행 전 별도의 heartbeat 승인 단계가 없다.
3. 출력에서 `settled`, `torque_off_confirmed: true`, 측정 각도와 전송 목표의 차를 확인한다. 다음 손목 또는 그리퍼 시험은 새 Dry-run과 별도의 토크 활성화를 거친다. 예상 방향과 다르거나 `stop_unconfirmed`가 나오면 독립 정지 수단으로 정지하고, 통신과 자세를 확인한다. 통신이 복구된 후 Jetson에서 토크 해제 재요청과 상태 조회를 수행할 수 있다.
   ```bash
   ros2 service call /robot/set_torque std_srvs/srv/SetBool '{data: false}'
   ros2 topic echo --once /robot/diagnostic_status std_msgs/msg/String
   ```

기본 진단 목표 증분은 관절별 최대 `0.008 rad`다. 5틱 시험에서 Wrist Roll 이동이 관측되지 않은 경우 PC에서 `--live --wrist-roll-rad 0.016`으로 Dry-run을 비교할 수 있다. 이 옵션은 직전 전송 목표를 기준으로 부호 있는 rad 증분을 요청한다. 담당자가 빈손 상태와 여유를 확인한 뒤에만 같은 명령에 `--execute`를 붙인다. 상한은 `±0.032 rad`이며, Jetson은 다른 다섯 축의 목표가 그대로일 때만 확대를 허용한다. 일반 `--wrist-roll`과 SAC Action의 기본 증분은 기존대로 적용한다.

목표 도달은 요청값과 양자화된 전송 목표의 차이 `0.002 rad`, 실측 위치와 같은 전송 목표의 차이 `0.004 rad`를 확인한다. 타임아웃에서도 마지막 전송·실측 위치와 Wrist Roll 최대 관측 이동량을 비교할 수 있다. 드라이버의 명령 보간은 최대 `0.10 rad/s`이며 실제 모터 속도는 실측한다. Jetson은 상태 메시지로 발급한 일회용 토큰을 자체 단조 시계 기준 `200 ms` 동안 받는다. 만료된 토큰, 이미 사용한 토큰, 이전 토크 세션의 토큰은 목표나 heartbeat에 사용할 수 없다. PC는 같은 토픽에서 수신한 메시지의 순서를 소스 타임스탬프로 확인하고, 보관 시간은 PC 로컬 수신 시각으로 잰다.

Jetson 로컬 타이머는 관절 읽기 `200 ms`, heartbeat `250 ms`, 목표 `750 ms`, 활성화 대기 `20 s`의 한계를 적용한다. PC는 목표 도달 또는 오류 뒤 heartbeat를 중지한다. Jetson은 남은 목표를 삭제하고 버스에 토크 해제를 요청한 뒤, 여섯 서보의 토크 해제 레지스터를 모두 확인한다. PC 통신이 단절되어도 Jetson 소프트웨어가 동작 중이면 이 절차는 계속된다. Jetson 전원·프로세스 장애, 직렬 버스 고장, 기계적 처짐은 현장의 독립 정지 수단과 지지가 필요하다. 실제 장비에서 watchdog 시간과 정지 거동을 확인한 후 사용한다.

### 6.4 관절별 틱 응답 측정

6.2절의 Jetson `--diagnostic` 드라이버와 PC ROS 환경을 사용한다. 빈손 상태에서 팔을 지지하고, 토크 해제 후에도 자세를 확인할 수 있도록 한다. 관절별 `±1`틱부터 시작한다. 다른 축은 5틱까지, Wrist Roll은 기존 허용 범위인 20틱까지 단계적으로 올릴 수 있다. 각 증분은 같은 준비 자세에서 방향별 반복으로 확인한다. 새 시도는 직전 `torque_off_confirmed`가 확인된 뒤 담당자가 따로 승인한다.

```bash
# PC — 여섯 관절의 1틱 후보만 출력
for joint in shoulder_pan shoulder_lift elbow_flex wrist_flex wrist_roll gripper
do
  python3 -B -m pick_place_sac.robot_action_diagnostic --live --joint-ticks "$joint" 1
done

# Jetson 별도 터미널 — 빈손·자세 확인 및 담당자 승인 후 한 회만 활성화
ros2 service call /robot/set_torque std_srvs/srv/SetBool '{data: true}'

# PC — 승인한 한 관절만 실행하고 새 CSV에 저장
mkdir -p measurements
JOINT=elbow_flex
TICKS=1
python3 -B -m pick_place_sac.robot_action_diagnostic --live --joint-ticks "$JOINT" "$TICKS" \
  --csv "measurements/${JOINT}_${TICKS}_$(date +%Y%m%d_%H%M%S).csv" --execute
```

CSV의 `sample`에는 실측과 해당 시점까지 Jetson이 전송한 목표, 차이, 틱 변화, 표본 간 속도가 들어간다. `summary`에서 방향에 맞는 1틱 움직임을 관측했는지(`responded`), 첫 도달과 동일 목표에 연속 세 표본이 들어온 정착 시각, 관측 피크 속도와 추종 오차를 확인한다. 도달과 정착은 Jetson 수락 시점부터 세며, 750ms 안에 관측하지 못한 값은 비워 둔다. 20Hz 피드백은 약 50ms 간격의 관측값이다. 반복해서 반응한 가장 작은 요청을 보고하고, 허용 범위에서 반응을 보지 못한 경우 그 범위만 기록한다.

`publish_to_ack_ms`는 PC가 받은 수락 응답까지의 시간이다. `publish_to_accept_upper_ms`는 기존 티켓과 양쪽 단조 시간의 경과로 구한 편도 상한이다. `publish_to_motion_sample_upper_ms`는 그 상한에 Jetson의 첫 움직임 관측까지의 시간을 더한 값이다. 정확한 편도 값에는 검증된 시계 동기화가 필요하며 양쪽 ROS 원시 시각을 함께 보관한다. 이 시험은 기존 진단 속도 상한 `0.10 rad/s`에서 작은 증분의 응답을 측정한다. 실물 SAC의 팔 상한 `0.35 rad/s`에서의 지속 속도는 별도 연속 구간에서 확인한다.

## 7. 직접 Action 연속 실행

PC의 `actions.json`에 실행 순서대로 Action을 넣는다. 배열은 기존 `[ΔX, ΔY, ΔZ, Δroll, Δflex, gripper_target]` 순서의 정규화된 6D Action이다. 특정 축만 시험할 때는 `xyz`, `roll`, `flex`, `gripper` 중 하나를 지정한다. 단독 Wrist Roll에는 `{"roll_rad": 0.016}`처럼 기존 단독 한계 내 rad 증분도 사용할 수 있다.

```json
[
  {"xyz": [0, 0, 0.2]},
  {"roll_rad": 0.016},
  {"flex": -0.1},
  {"gripper": "open"},
  [0, 0, 0, 0, 0, -1]
]
```

양쪽에서 같은 코드·제어 YAML과 기존 ROS 2 환경을 사용한다. 먼저 6절의 위치·작업공간·토크 OFF를 확인한다. Jetson에서 기존 드라이버를 종료한 뒤, 프로젝트의 `source_code`에서 연속 목표 모드를 시작한다.

```bash
# Jetson
python3 -B -m pick_place_sac.arm_io_feedback --diagnostic --action-session

# PC, 같은 ROS_DOMAIN_ID에서 조회 및 Dry-run
ros2 topic echo --once /robot/diagnostic_status std_msgs/msg/String
python3 -B -m pick_place_sac.robot_action_diagnostic --live --action-sequence actions.json
```

Dry-run은 현재 자세에서 각 입력의 후보를 독립 계산한다. 실제 연속 실행은 이전 목표가 도달한 뒤의 실측 관절·전송 목표로 다음 Action을 계산한다. 빈손과 팔 지지 상태를 확인한 담당자가 6절의 토크 서비스를 한 번 활성화한 뒤 다음 명령을 실행한다.

```bash
# PC, 승인된 실제 실행
python3 -B -m pick_place_sac.robot_action_diagnostic --live --action-sequence actions.json --execute
```

토크는 세션 내 Action 사이에 유지된다. Jetson이 Week9 보간 종료와 엔코더 추종을 확인하면 PC는 그 판정과 새 피드백을 받아 다음 입력으로 진행한다. 로그의 `encoder_target_changed`가 false이면 양자화 후 같은 목표를 유지한 것이다. 그리퍼 시작 위치가 정책 목표 범위 밖이면서 관절 한계 안이면, 기존 증분 한계로 범위 안쪽에 접근할 수 있다.

기존 20초 가동 창과 목표별 750 ms 타임아웃을 적용한다. 입력 소진 또는 오류 때 PC가 토크 해제를 요청하고, 통신이 끊기면 Jetson watchdog이 처리한다. 마지막 JSONL 줄에서 `torque_off_confirmed`를 확인한다. 회차별 출력에는 Action, 요청·전송·실측 관절, 실측 FK의 TCP와 추종 오차가 들어간다. 회차 사이 토크 해제 후 팔이 처졌으면 팔을 물리적으로 지지한 상태에서 다시 유효한 준비 자세를 확인한다.

이 세션은 목표별 도달을 기다리는 진단용이다. [40 ms 연속 정책 제어](#8-40-ms-연속-정책-제어)는 별도 실행 모드에서 사용한다.

### 실습과의 차이

| 실습 | 재사용하거나 구분한 동작 |
| --- | --- |
| Week4 | `/joint_states`의 `JointState`와 `/get_joint_state`의 `Trigger`로 통신을 검증했다. 현재 드라이버는 Week9의 `/real/joint_states`와 PC 수신 시각을 이용한다. |
| Week5 | `/joint_targets`와 `/safety/torque_enable`, 20 Hz 상태 및 30 Hz 위치 보간, 속도/가속 레지스터 3000/30이다. 관절별 목표를 현재 명령에서 보간하는 동작을 Week9 드라이버로 유지한다. |
| Week6 | `/target_pose`와 Boolean `/gripper_open`을 사용한다. 위치 IK 허용 잔차는 20 mm, 그리퍼는 0/0.8 rad, 상태/제어는 50/100 Hz, 레지스터는 32767/50이다. 프로젝트는 6D Action의 연속 그리퍼 0.055–0.55 rad와 기존 1 mm IK를 사용한다. |
| Week9 | `/joint_targets`와 `/robot/set_torque`, 20/30 Hz, 목표 유지 재전송 10 Hz, 레지스터 3000/30이다. 실제 드라이버와 현재 자세를 먼저 기록하는 토크 활성화를 그대로 사용한다. 프로젝트 진단은 별도 목표 토픽, 관절 증분 0.008 rad와 Roll 단독 0.032 rad, 보간 상한 0.10 rad/s 및 토크 레지스터 확인을 적용한다. |

0.016 rad 요청에 실측 이동이 0.00614 rad 항목으로 끝났다면 차이는 약 0.00986 rad다. 현재 0.004 rad 추종 허용 범위 밖이며 엔코더 반올림만으로 설명되지 않는다. 이 사례와 일부 XYZ 축의 추종 부족은 통과시키지 않는다. 실제 개체의 최소 응답 증분과 부하별 정착 시간은 실물에서 측정한다.

## 8. 40 ms 연속 정책 제어

6절의 빈손·팔 지지·작업공간 점검과 ROS 설정을 적용한다. 두 장비의 `source_code`에서 실행한다.

정책 번들의 훈련 작업공간은 X 180–420mm, Y −120–120mm, Z 6–120mm이다. 실측 `base_link` TCP가 `[160.00, -41.30, 57.41]`mm이면 먼저 아래의 작업공간 진입 절차를 사용한다. 토크를 켜기 전에 관절 영점·부호와 TCP 좌표계를 확인한다. 비교 기준인 [시뮬레이션 준비 자세](source_code/pick_place_config.yaml#L20)의 FK는 약 `[225, 0, 15]`mm다.

```bash
# Jetson. 기존 드라이버를 종료한 뒤 시작
python3 -B -m pick_place_sac.arm_io_feedback --policy-control

# PC. 관절 위치와 Jetson의 disarmed 상태 확인
ros2 topic echo --once /real/joint_states sensor_msgs/msg/JointState
ros2 topic echo --once /robot/diagnostic_status std_msgs/msg/String
cat > /tmp/pickplace-actions.json <<'JSON'
[[0,0,0.1,0,0,1],
 [0,0,0,0.1,0,1],
 [0,0,0,0,-0.1,1],
 [0,0,0,0,0,-1],
 [0,0,0,0,0,1]]
JSON
python3 -B -m pick_place_sac.ros_policy_candidate stream --actions /tmp/pickplace-actions.json

# Jetson의 별도 터미널. 담당자가 승인한 뒤 토크 활성화
ros2 service call /robot/set_torque std_srvs/srv/SetBool '{data: true}'

# PC. 실제 빈손 시험
python3 -B -m pick_place_sac.ros_policy_candidate stream --actions /tmp/pickplace-actions.json --execute
```

Action 순서는 XYZ, Wrist Roll, Wrist Flex, 그리퍼다. 그리퍼 `+1`은 열기, `-1`은 닫기이며 `0`은 중간 개도를 요청한다. 예제의 마지막 두 행은 한 주기씩만 요청하므로 전 범위 개폐 시험은 같은 행을 여러 주기 반복한다. Dry-run에서는 새 실측 및 전송 목표를 읽어 후보를 표시한다. 토크가 꺼져 전송 목표가 없으면 실측 자세를 사용한다. 마지막 로그의 `torque_off_confirmed`를 확인한다. 통신 장애로 PC에서 확인할 수 없으면 Jetson의 `disarmed` 또는 `stop_unconfirmed`를 직접 확인한다.

SAC 번들과 큐브 검출기가 준비되면 PC에서 입력만 `stream --bundle policies/sensor36_v11g_sac`로 바꾼다. 첫 Action에는 유효한 큐브 검출과 관절 속도가 필요하다. 발행 전에는 같은 명령을 Dry-run으로 확인한다. 이 번들의 `policy_control.yaml`은 기존 정책과 동일하다.

PC가 유일한 보호 드라이버의 `armed` 상태를 확인한 뒤 시작에 실패하면 토크 해제를 요청하고 Jetson의 확인 결과를 출력한다. PC가 ROS 연결이나 드라이버 상태 자체를 확인할 수 없으면 Jetson 터미널에서 `disarmed` 또는 `stop_unconfirmed` 상태를 직접 확인한다.

PC는 마지막 실제 관측을 40 ms 주기에서 재사용할 수 있다. Jetson은 Week9의 20 Hz 관측, 30 Hz 보간, 속도·가속 레지스터 3000/30을 사용한다. 관절 속도는 Week9 설정과 학습에 사용한 상한 중 작은 값으로 제한한다. 진단용 0.008 rad 증분과 0.10 rad/s는 정책 모드에서 사용하지 않는다. 추종 감시의 축별 기준은 해당 속도로 관측 한 주기와 보간 한 주기 동안 움직일 수 있는 각도에 엔코더 한 틱을 더한 값이다. 로컬에서 새 엔코더 값이 들어올 때만 누적 오차를 평가한다.

### 공식 준비 자세로 이동

관절 순서는 `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`다. 목표는 `[0, -0.767, 1.515, 0, 0, 0.2] rad`이며 TCP는 약 `[225, 0, 15] mm`다. 실물 영점과 회전 방향을 Week9 설정 및 관절 피드백과 대조한다. 빈손에서 실물 작업판, 팔 링크, 카메라와 케이블의 여유를 확인한다.

`--ready-pose`는 실측 자세에서 관절 경로를 샘플링해 TCP 제한과 MuJoCo 모델의 이동 링크·작업판 접촉을 검사한다. 실물 여유는 현장에서 따로 확인한다. Week9 전송 확인 후 다음 증분을 이어 보내며, 축별 누적 목표는 실측보다 최대 `0.012 rad` 앞설 수 있다. 기존 진단 속도 `0.10 rad/s`와 20초 가동 창을 적용하므로 작업공간 안의 준비 자세 근처에서 시작한다.

```bash
# Jetson — 기존 arm_io 하나를 종료한 뒤, source_code에서
python3 -B -m pick_place_sac.arm_io_feedback --diagnostic --action-session --ready-pose

# PC — source_code에서 실측 자세 기반 경로 검사
python3 -B -m pick_place_sac.robot_action_diagnostic --live --ready-pose

# Jetson 별도 터미널 — 경로 확인 후 실행 직전에 토크 ON
ros2 service call /robot/set_torque std_srvs/srv/SetBool '{data: true}'

# PC — 감독 하에 보호 세션으로 이동
python3 -B -m pick_place_sac.robot_action_diagnostic --live --ready-pose --execute
```

`status: settled`와 `torque_off_confirmed: true`를 확인한다. 자세가 처질 수 있으므로 토크 해제와 드라이버 전환 후 실측 관절값을 다시 확인한다. 준비 자세를 유지하면 Jetson의 진단 드라이버를 종료하고 8절의 `--policy-control`로 전환한다. PC에서는 `stream --bundle policies/sensor36_v11g_sac --duration 3`으로 먼저 Dry-run을 한다.

### 작업공간 진입

X만 정책 하한보다 작고 150mm 이상일 때 사용할 수 있다. 150mm는 Week12의 시뮬레이션 EEF X 하한을 차용한 진입 제한이다. 실물 경로는 빈손으로 확보하고 TCP뿐 아니라 팔 링크 전체와 주변 장비의 여유를 확인한다. 아래 Dry-run은 첫 증분과 TCP 목표를 보여 준다. 실물에서는 X가 증가하고 TCP가 내려가지 않는 단일 팔 관절 증분을 보낸 뒤 추종을 확인한다. TCP의 Y와 높이는 기존 한계 안에서 움직일 수 있으므로 전체 경로의 여유가 필요하다. 손목·그리퍼 자세를 유지하고, 실측 FK가 정책 범위에 들어오면 토크를 해제한다. 진입 실패 시 마지막 측정값과 Jetson 상태를 확인한다.

```bash
# Jetson — 기존 드라이버를 종료한 뒤 시작
python3 -B -m pick_place_sac.arm_io_feedback --diagnostic --action-session --workspace-entry

# PC — 첫 증분 확인
python3 -B -m pick_place_sac.robot_action_diagnostic --live --workspace-entry

# Jetson 별도 터미널 — 담당자가 실제 경로를 확인하고 승인한 뒤 토크 ON
ros2 service call /robot/set_torque std_srvs/srv/SetBool '{data: true}'

# PC — 진입 후 torque_off_confirmed 확인
python3 -B -m pick_place_sac.robot_action_diagnostic --live --workspace-entry --execute
```

토크 해제 후 자세가 작업공간 안에 남아 있는지 다시 읽는다. 그 뒤 Jetson을 `--policy-control`로 시작하고 정책 Dry-run을 확인한다.
