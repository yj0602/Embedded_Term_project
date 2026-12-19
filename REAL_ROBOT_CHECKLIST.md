# 7조 Pick-and-place 실물 시험 체크리스트

대상은 **2026-12-01(KST) 실물 점검**이다. 아래 각도, 위치, 간격은 MuJoCo에서 얻은 후보와 측정값이다. 실물 영점, 액추에이터 피드백, 힘 제한 및 안전 작업공간은 아직 검증되지 않았다. 담당자가 보정하고 실험실 안전 절차와 승인된 한계를 확인한 뒤 다음 순서로 진행한다.

## 1. 전원 인가 전과 첫 움직임

- [ ] 로봇과 작업판이 고정돼 있고 케이블·공구·카메라가 가동 영역 밖에 있는지 확인한다. 조작자와 정지 담당자를 정하고 장비의 정지·전원 차단 위치 및 동작을 확인한다. 암을 움직이는 동안 사람의 손을 작업영역에 넣지 않는다.
- [ ] 담당자가 관절별 안전 제한, 속도·가속도, 그리퍼 전류·힘 제한을 설정한다. 통신 끊김·오래된 상태·IK 실패 시 안전하게 보류하거나 정지하는지 빈 손에서 확인한다. 재구동은 원인을 확인하고 준비 상태로 복귀한 뒤 진행한다.
- [ ] 기존 실습 절차로 관절 이름·영점·양의 회전 방향과 읽기 단위를 확인한다. 작은 명령으로 어깨, 팔꿈치, 손목, 그리퍼의 제어기와 피드백을 대조한다. 시뮬레이션에서 그리퍼 관절각 증가가 열림이었으므로 실물에서도 작은 변화부터 방향을 확인한다.
- [ ] 빈 손으로 개폐할 때 명령각, 실제 각도, 같은 깊이의 턱 간격, 자체 간섭을 기록한다. 큐브를 쓰는 조건에서는 승인된 힘·전류 한계 안에서 파지 전후의 각도 정체, 전류 또는 가용한 피드백을 비교한다. 전체 끝단 및 강한 폐쇄 명령을 처음부터 실물에 적용하지 않는다.

장비가 SO-101 호환인 경우 관절 위치 기준은 담당 장비의 보정 절차와 대조한다. [LeRobot SO-101 공식 보정 문서](https://huggingface.co/docs/lerobot/en/so101#calibrate)

## 2. 기준좌표, TCP와 도달 범위

- [ ] 작업판의 격자와 빨간 인쇄 기준점 `(0.270, 0.000) m`으로 카메라 좌표와 로봇의 +X·+Y 방향을 맞춘다. 인쇄 기준점과 로봇 베이스 원점을 구분한다. 목표 중심과 50 × 50 mm 테두리를 확인한다.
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

## 6. Jetson과 PC 연결

팔이 지지된 상태에서 기존 드라이버의 토크를 해제하고 종료한다. 새 드라이버를 시작한 뒤에도 활성 토크와 자세 유지가 확인될 때까지 팔을 지지한다. 프로젝트 `source_code`에서 준비 자세와 SAC에 같은 Jetson 드라이버를 사용한다. 실습과 같은 로봇·작업판 장착 상태에서는 `robot.worktable_z_mm: null`인 기본 설정으로 실행한다. PC와 Jetson이 같은 모델의 작업판 상면을 사용한다. 설치가 바뀌었으면 그 설치에서 확인한 높이를 기존 `source_code/pick_place_config.yaml`에 지정한다.

```bash
# Jetson
source ~/ros2_base/install/setup.bash
source ~/week9/install/setup.bash
python3 -B -m pick_place_sac.arm_io_feedback

# PC, 같은 ROS_DOMAIN_ID
source /opt/ros/humble/setup.bash
ros2 topic info /joint_targets --verbose
ros2 topic echo --once /real/joint_states sensor_msgs/msg/JointState
```

`/arm_io` 하나를 확인한다. 명령은 Week9 `/joint_targets`의 `JointState`이며 각도 단위는 rad다. PC와 Jetson을 함께 갱신한다. 기본 검사 평면은 Week9 기반 모델의 작업판 상면인 약 −4.85 mm다. Week6의 0 mm는 TCP 목표 하한이었다. Jetson은 선택한 작업판 평면과 양쪽 턱의 최저점을 비교한다. 작업판·매트·베이스 장착 높이나 기울기가 모델과 다르면 실제 간섭 여부는 설치를 확인해야 판단할 수 있다.

PC 정상 종료와 오류 종료는 `/robot/hold`를 사용한다. Jetson은 남은 이동을 취소하고 마지막 전송 목표를 유지한다. 명령이나 관절 피드백이 0.5초 동안 끊겨도 같은 방식으로 새 이동을 차단한다. `hold_confirmed`는 각 서보의 목표·토크 레지스터 확인 결과다. `stop_reason`에 Jetson 최초 정지 원인이 남는다. 유지가 확인되지 않거나 전원이 끊기면 현장 물리 지지·정지 절차를 사용한다. 명시적인 토크 해제는 팔을 지지한 상태에서 실행한다. Jetson 드라이버를 내리기 전에도 동일한 절차로 토크 해제를 확인한다.

```bash
ros2 service call /robot/hold std_srvs/srv/Trigger '{}'
ros2 service call /robot/set_torque std_srvs/srv/SetBool '{data: false}'
```

## 7. 공식 준비 자세로 이동

목표는 관절 순서대로 `[0, -0.767, 1.515, 0, 0, 0.2] rad`이며 TCP는 약 `[225, 0, 15] mm`다. 빈손에서 실측 시작 자세와 작업판, 팔 링크, 케이블 여유를 확인한다. 미리보기는 Week9 명목 관절 속도로 움직일 때 관절 한계, 같은 작업판 평면에 대한 팔 링크·집게의 간섭을 검사한다. 설정값을 비워 두면 미리보기와 실물 제어에서 모두 MuJoCo 작업판을 사용한다. 직접 경로가 작업판과 간섭하면 고정 중간 자세 `[0, -1.067, 1.215, 0, 0, 0.2] rad`를 거치는 두 구간을 확인한다. `waypoint_rad`가 있으면 그 자세를 먼저 보낸다. 실물 준비와 Jetson은 같은 모델 또는 설정 높이를 사용한다. 첫 정책 목표부터 Jetson은 SAC TCP 작업공간을 검사한다.

```bash
# PC, source_code
../.venv/bin/python -B -m pick_place_sac.robot_action_diagnostic --live --ready-pose

# 경로 확인 후 실제 이동. 위 Jetson 드라이버를 계속 사용한다.
../.venv/bin/python -B -m pick_place_sac.robot_action_diagnostic --live --ready-pose --execute
```

단독 준비 자세 실행은 실측 최대 오차가 0.02 rad 이내면 완료하고 자세를 유지한다. 정책으로 바로 이어가려면 다음 절의 `--prepare`를 사용한다.

## 8. 40 ms 연속 정책 제어

PC에서 큐브 검출을 확인하고 SAC Dry-run을 실행한다. 유효한 큐브 검출, 관절 위치·속도가 첫 후보에 필요하다.

```bash
ros2 topic echo --once /pickplace/cube std_msgs/msg/String
../.venv/bin/python -B -m pick_place_sac.ros_policy_candidate stream \
  --bundle policies/sensor36_v11g_sac --prepare --duration 3
```

Dry-run에서 현재 자세가 준비 자세와 다르면 경로만 표시한다. 이미 준비 자세에 있으면 실제 센서로 정책 후보까지 출력한다. 담당자가 작업공간과 큐브 배치를 확인한 뒤 같은 Jetson 드라이버에 정책을 연결한다.

```bash
../.venv/bin/python -B -m pick_place_sac.ros_policy_candidate stream \
  --bundle policies/sensor36_v11g_sac --prepare --duration 30 --execute
```

통합 실행은 준비 단계에서 토크를 켜고, 실측·적용 목표와 카메라가 준비되면 토크를 유지한 채 SAC로 넘어간다. 준비 또는 센서 확인에 실패하거나 Ctrl+C로 중단하면 남은 목표를 취소하고 자세 유지를 요청한다. 정책 시간은 첫 SAC Action부터 계산한다.

직접 Action은 `--bundle` 대신 `--actions <actions.json>`을 사용한다. 배열 순서는 XYZ, Wrist Roll, Wrist Flex, 그리퍼이며 그리퍼 Action의 `+1`은 열기, `-1`은 닫기다. 정책과 직접 입력은 같은 IK를 거친다. XYZ 증분의 기준은 정책이 적용 목표의 TCP, 직접 입력이 실측 TCP다. Jetson은 고정 40 ms 타이머에서 최신 목표에 Week9 관절별 속도 제한을 한 번 적용한다. 로그의 `requested_tcp_xyz_m`, `goal_tcp_xyz_m`, `tcp_xyz_m`은 요청, 보간 전 IK 관절 목표의 TCP, 실측 FK다. `policy_cube_xy_m`과 `policy_cube_yaw_rad`는 Sensor36에 저장된 검출값이며 yaw는 사각형 대칭으로 π/2 주기다. `policy_cube_yaw_sin_cos`에 정책에 전달된 yaw의 두 성분을 기록한다.
