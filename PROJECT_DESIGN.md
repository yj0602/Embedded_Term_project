# Advanced 단일 큐브 Pick-and-place 설계

2026-11-29 기준 설계 초안이다. 아래에서 **확인**은 소스, PDF 또는 읽기 전용 모델 계산으로 확인한 사항이고, **제안**은 구현이나 팀 합의가 필요한 사항이다. 현재 검증된 Windows 환경과 Push 실행 결과는 [DEVELOPMENT.md](DEVELOPMENT.md)에 있다.

## 1. 요구사항과 범위

| 항목 | 기준 |
| --- | --- |
| 시작 | 제공 로봇·작업판, 배정 색상의 한 변 25 mm 큐브 하나. `base_link` 기준 중심 X `[0.270, 0.330] m`, Y `[-0.060, 0.060] m`, yaw `[-π, π]`에서 무작위 배치한다. 범위는 큐브 중심에 적용한다. 실물은 검사자가 지정하고 각 축 배치 오차는 ±5 mm 이내다. 빈 그리퍼가 큐브와 닿지 않는 준비 자세에서 시작한다. |
| 좌표 | `base_link` 원점은 모델의 `baseframe`이다. 교수님 탑뷰에서 위가 +X, 왼쪽이 +Y다. 작업판 인쇄 기준점 `(0.270, 0.000)`은 베이스 원점과 구분한다. |
| 목표 | 중심 `(0.390, 0.000) m`인 축 정렬 50 × 50 mm 정사각형. X `[0.365, 0.415] m`, Y `[-0.025, 0.025] m`. 체커 한 칸은 60 mm이고 장면에 목표 큐브는 없다. |
| 성공 | 실제 파지 → 밑면을 작업판에서 들어 올림 → 파지한 채 운반 → 내려놓고 그리퍼 완전 해제 → 작업판에 지지된 큐브 밑면 전체가 목표 안에서 2초 이상 연속 유지. 유지까지 물리 시간 30초 이내여야 한다. |
| 제출 | 최종 정책·설정으로 시뮬레이션 Seed 0~9의 10회 전체를 영상 1개로 기록한다. 매 회 시작 배치·성공 여부·종료 원인과 영상의 회차·Seed·물리 시간, 마지막의 전체 성공률이 필요하다. 회차 내부 편집·배속은 금지된다. 실물은 동일 최종 정책·설정으로 4회 시험하며 평가자가 상위 3회를 반영한다. |

근거는 [교수님 안내 PDF](docs/TERM_PROJECT.pdf) pp. 1–4, 6–7과 [7조 계획서](<docs/7조_텀프로젝트_계획서 (1).pdf>) p. 1이다. 7조 계획서에는 양쪽 그리퍼 접촉 기반 파지 검사, SAC의 ΔXYZ 출력, 규칙 기반 단계·그리퍼 제어, 가림 시 FK 기반 위치 추정, 기본·개선 보상 비교가 명시돼 있다.

## 2. 기존 소스와 재사용 범위

경로는 프로젝트 루트 기준이며 줄 번호는 현재 Push 소스의 위치다.

| 파일과 위치 | 현재 책임·호출 관계 | 적용 범위 |
| --- | --- | --- |
| [config.yaml](source_code/config.yaml#L1) L1–101 | 작업면 Z, 두 큐브 범위와 배치 확률, 관절 준비 자세, XYZ 제어, 종료, 학습·평가 설정. `env.py`와 학습·평가 진입점이 각 섹션을 읽는다. | 설정 분리와 저장 형식 참고. Pick-and-place의 배치·목표, 안전 작업공간, 시간과 정책 버전은 별도 설정. |
| [robot.xml](source_code/models/robot.xml#L27) L27–376, 709–715 | 로봇 계층, 관절, 액추에이터, `baseframe`, `gripperframe`, `moving_fingertip`, `front_view`, 충돌 메시. | 원본 그대로 포함. |
| [physicai_arm.xml](source_code/models/physicai_arm.xml#L1) L1–17, 18–58 | `robot.xml` 포함. 물리 간격, `floor`, 비충돌 체커, 작업대 충돌체, 바스켓과 `top_view` 정의. | 원본 그대로 포함. 장면에서 이 파일이 참조하는 소재를 선언한다. |
| [push_scene.xml](source_code/models/push_scene.xml#L3) L3–30 | `physicai_arm.xml` 포함, 조명·소재·텍스처, 대상과 목표의 자유 큐브 두 개를 추가한다. | 새 장면의 구성 참고. 대상 자유 큐브와 작업판 소재·카메라 자산 재사용. |
| [env.py](source_code/week12_sac/env.py#L37) L37–272 | `MovingJawContactEnv`의 별칭은 `PushEnv`. `_load_model()`은 Windows 비ASCII 경로에서 XML·자산을 가상 파일 시스템으로 읽는다. 생성자가 모델·물리 데이터·IK 데이터, 이름 기반 ID, 설정과 Gym 공간을 구성한다. | 모델 로더와 이름 기반 ID 처리 참고. 부모 클래스가 목표 큐브를 필수 조회하므로 독립 Gym 환경을 작성한다. |
| [env.py](source_code/week12_sac/env.py#L292) L292–512 | `reset()`은 `_base_to_world()`, `_place_cube()`, `_solve_ik()` 등으로 두 큐브와 시작 상태를 배치한다. `step()`은 ΔXYZ → 범위 제한 → 위치 IK → `mj_step()` → 종료/보상/관측 순서다. | 좌표 변환, seed 초기화, 자유 관절 초기 배치, 감쇠 최소제곱 IK와 서브스텝 루프를 참고. 목표 큐브, 밀기 준비점 조건, 고정 손목·그리퍼를 새 환경에 가져오지 않는다. |
| [env.py](source_code/week12_sac/env.py#L513) L513–745 | 대상·목표 접촉과 작업영역 이탈 판정, 위치 조회, Top 투영, 관측 조립과 `info`, `render_camera()`·`close()` 담당. | 접촉 순회·진단·렌더러 종료 구조 참고. 두 큐브 접촉 성공과 픽셀·밀기 전용 관측은 별도 설계. |
| [observation.py](source_code/week12_sac/observation.py#L12) L12–154 | `ObservationBuilder.reset()`과 `.build()`가 관절 5개, 손끝/큐브 픽셀·변화량, 이전 행동, 밀기 단계 힌트 등을 38차원 `float32`로 정규화한다. | 고정 순서·범위·Dtype 검사와 관측 이력 초기화 방식 참고. 기존 phase는 픽셀 기반 힌트이며 제어 상태 머신은 없다. |
| [reward.py](source_code/week12_sac/reward.py#L6) L6–65 | `week12_reward(step)`가 `before/after`, Action, 성공·실패를 받아 접근·진행·방향·시간·행동·성공·실패 항과 합을 반환한다. | `step`의 입력 구조와 보상 분해 로그를 참고. Push 수식과 계수는 원본에 남기고 새 보상을 별도로 작성한다. |
| [train.py](source_code/week12_sac/train.py#L34) L34–251 | `main()`이 설정 → `PushEnv`/`Monitor` → `SAC`/`learn()`을 호출한다. 진행·검증·체크포인트 콜백과 TensorBoard, 설정·보상 사본, 정책 ZIP 및 `metrics.json`을 기록한다. 설정의 `network_architecture`는 SB3의 `net_arch`로 전달한다. | SAC 구성, 체크포인트, 실행별 기록 및 CPU 설정을 참고. 새 환경 팩토리·태스크 지표·관측 버전이 필요하다. |
| [evaluate.py](source_code/week12_sac/evaluate.py#L17) L17–249 | 정책 경로 해석, `SAC.load(..., device="cpu")`와 버전 확인, 결정적 `predict()` 루프, 시나리오별 요약 JSON·회차 CSV 생성. `train.py`의 검증 콜백도 `evaluate_model()`을 호출한다. | 경로·결정적 평가·로그 형식 참고. 새 평가 단위는 고정 seed와 Advanced 종료 이유다. |
| [inspect_environment.py](source_code/week12_sac/inspect_environment.py#L11), [visualize.py](source_code/week12_sac/visualize.py#L32), [visualization.py](source_code/week12_sac/visualization.py#L108) | `inspect`가 `--reset-only`, Gym 검사와 보상 합을 확인한다. `visualize.main()`은 선택적 정책, MuJoCo viewer와 Top·Front 영상을 연결한다. `top_view_bgr()`와 `front_view_bgr()`가 오버레이를 만든다. | 검사 패턴과 viewer·카메라 재사용. 목표 사각형·밑면·phase·물리 시간·유지 시간 표시로 교체한다. |
| [run_on_cpu.py](source_code/run_on_cpu.py#L12) L12–74 | `pin_to_cpu()`가 Windows 논리 CPU 하나에 고정하고 `main()`이 `--mode`에 대응하는 기존 `week12_sac` 모듈을 `runpy`로 실행한다. | Windows 실행 참고. 새 패키지는 직접 `python -m`을 사용하고, 필요하면 Pick-and-place 전용 래퍼를 추후 추가한다. |

## 3. 로봇과 파지 가능성

### 모델과 코드에서 확인한 사실

| 항목 | 확인 내용 |
| --- | --- |
| 그리퍼 | `moving_jaw_so101_v1`의 `gripper` hinge, 로컬 축 `(0, 0, 1)`, 범위 약 `[-0.174533, 1.745329] rad`(−10°~100°). 같은 이름의 position actuator `ctrlrange [-0.17453, 1.74533]`, `forcerange [-3.35, 3.35]`. `sts3215` 위치 제어 기본값 `kp=998.22`, `kv=2.731`. [robot.xml L17–20, L251–252, L715](source_code/models/robot.xml#L251) |
| 손목 | `wrist_flex` hinge 약 `[-1.658063, 1.658063] rad`, `wrist_roll` hinge 약 `[-2.743847, 2.841206] rad`. 둘 다 로컬 Z축, 같은 이름의 position actuator 사용. `wrist_roll`은 베이스 Z축 yaw와 같은 값으로 간주할 수 없고 FK로 자세를 확인해야 한다. [robot.xml L59–67, L713–714](source_code/models/robot.xml#L59) |
| 기존 제어 | 초기화에서 손목 flex/roll `0 rad`, 그리퍼 `0.2 rad`로 덮어쓰고 `step()`마다 동일한 position 목표를 `data.ctrl`에 쓴다. 가동 중 개폐나 자세 단계 제어는 없다. [config.yaml L47–59](source_code/config.yaml#L47) · [env.py L147–162, L445–447](source_code/week12_sac/env.py#L147) |
| 실제 접촉 메시 | 고정 턱은 `gripper` body의 `fixed_jaw_collision_01`~`fixed_jaw_collision_178`, 이동 턱은 `moving_jaw_so101_v1`의 `moving_jaw_collision_01`~`moving_jaw_collision_119`. 총 297개다. `visual` 클래스는 `contype=0`, `conaffinity=0`이다. [robot.xml L8–14, L72–249, L255–373](source_code/models/robot.xml#L72) |
| 큐브·판 | `object_cube_geom`은 자유 관절 `object_cube_free` 아래 box다. 반변 0.0125 m, 질량 0.011 kg, XML 마찰 `1.10 0.02 0.001`, `condim=4`. `floor`는 물리 지지 box이며 마찰 `0.90 0.02 0.001`, `condim=4`, 상면 Z `−0.0048495945 m`다. `checker_surface`는 비충돌 시각 요소다. 표기 마찰은 개별 geom 값이며 실제 접촉의 유효 마찰과 파지 성능은 실행에서 확인한다. [push_scene.xml L23–29](source_code/models/push_scene.xml#L23) · [physicai_arm.xml L12–17](source_code/models/physicai_arm.xml#L12) |
| EEF와 손끝 | 제어점 `gripperframe`은 `gripper` body의 고정 site로, 부모 로컬 위치 `(-0.0079, -0.000218121, -0.0981274)` m다. `moving_fingertip`은 이동 턱 body의 관측 site로, 로컬 위치 `(-0.01029, -0.08195, 0.01887)` m다. 개폐하면 두 점의 상대 위치가 바뀐다. [robot.xml L250–252, L374](source_code/models/robot.xml#L250) · [env.py L541–562](source_code/week12_sac/env.py#L541) |
| 기존 IK | `mj_jacSite`의 위치 Jacobian에서 `shoulder_pan`, `shoulder_lift`, `elbow_flex` 세 열만 사용한다. `gripperframe` 위치만 풀고 관절 한계, 0.12 rad 반복별 제한, 명령당 0.22 rad 제한, 실패 시 축소 시도를 적용한다. 설정은 45 반복·감쇠 0.015·수락 오차 10 mm이다. 위치 IK는 자세·충돌·연속 경로를 검사하지 않는다. [env.py L22–34, L409–511](source_code/week12_sac/env.py#L409) · [config.yaml L59–68](source_code/config.yaml#L59) |
| 기존 높이와 시간 | EEF X `[0.15, 0.40]`, Y `[-0.14, 0.14]`, Z `[0.008, 0.035] m`로 명령을 제한한다. 큐브 중심 허용 최대 높이는 작업면 위 0.065 m다. timestep 2 ms × 25 서브스텝 = 통상 0.05 s/Action이며 접촉 시 조기 중단된다. 220 Step 제한은 최대 약 11 s다. [config.yaml L4–12, L59–72](source_code/config.yaml#L4) · [physicai_arm.xml L5](source_code/models/physicai_arm.xml#L5) |

### 읽기 전용 모델 계산과 확인 과제

- 기존 장면과 시드 12의 초기 자세에서 그리퍼 관절각만 바꿔 `mj_forward()`로 형상을 계산했다. 이동 손끝 site와 고정 턱 충돌 메시의 최근접 정점 거리는 `q=-0.17453, 0, 0.2, 0.6 rad`에서 각각 약 `3.9, 17.9, 34.4, 66.0 mm`였다. 이 구간에서 각도를 키우면 여는 방향임을 뒷받침한다. 전 범위에서 단조로운 턱 폭을 의미하지 않으며, 접촉면 사이 실제 간격도 아니다. 저속 개폐와 큐브 파지로 명령값과 실물 방향을 보정해야 한다.
- 손목을 고정한 채 기존 `_solve_ik()`로 `(0.390, 0)`의 `gripperframe` Z `0.008, 0.015, 0.025, 0.035, 0.050, 0.080 m`를 개별 계산했다. 반환 관절로 다시 FK한 위치 잔차는 모두 약 0.007 mm 이하였다. Z 0.050, 0.080 m는 IK 직접 호출 결과이고 현재 `step()`의 높이 제한을 넘는다. IK 해가 보여 주는 것은 개별 위치의 기하학적 도달 가능성까지다. 파지 자세, 그리퍼의 작업판 간섭, 관절 속도·힘, 접근과 운반의 연속 경로, 위치 오차 10 mm가 25 mm 큐브에 미치는 영향은 별도로 검증한다. 이 계산 동안 물리 시간은 0 s였다.

### 물리 진단 결과

별도 [진단 제어](source_code/pick_place_sac/diagnostics.py)와 [스크립트 CLI](source_code/pick_place_sac/diagnose_grasp.py)를 구현했다. 스크립트는 EEF 위치 IK의 손목 목표를 배치별로 지정하고 액추에이터 목표를 시간에 따라 보간한다. 중앙 0°에서 실제 양쪽 턱 접촉 및 리프트를 먼저 확인한 뒤, +15°, -15°, +30°의 세 고정 진단 배치를 실행했다. 네 배치 모두 밑면 최저점이 작업판보다 39.7 mm 이상 높은 상태를 1초간 유지했다. 과폐쇄 비교에서는 양쪽 접촉이 순간적으로 있었으나 큐브가 판에서 안정적으로 떨어지지 않았다. 따라서 파지 여부는 접촉과 지속 리프트를 함께 확인한다. 측정 기준은 [개발 기록](DEVELOPMENT.md#그리퍼-개폐와-물리적-파지리프트-진단)에 있다.

멀리 놓인 +30° 배치는 `wrist_flex` 상한 부근에 도달했다. 목표 중심에 대한 기존 3축 점 위치 IK 결과에 더해, 다음 단계에서는 파지한 모델의 실제 자세와 큐브를 포함한 연속 경로를 검증해야 한다.

### 전체 동작 진단

[전체 동작 CLI](source_code/pick_place_sac/diagnose_place.py)는 먼저 빈 손의 목표 상공·하강·후퇴를 검사하고 중앙에서 기존 파지·리프트를 수행한다. 손목을 별도 목표로 지정하며, 안정적인 목표점 사이를 액추에이터로 이동한다. 중앙은 운반·판 위 하강·해제 뒤 밑면 네 꼭짓점의 2초 연속 포함 조건을 물리 시간 19.382초에 충족했다. 다른 세 고정 배치는 운반 중 접촉 기준 이탈로 중단했다. Seed 0~9 진단에서는 다섯 회가 성공했다. 이 결과는 로컬 진단 스크립트의 물리 타당성 자료다. [측정 및 실패 기록](DEVELOPMENT.md#전체-pick-and-place-물리-진단)

[PlacementTracker](source_code/pick_place_sac/success.py)는 2 ms 물리 샘플에서 파지·리프트·파지한 운반·판 지지 이력과 연속 유지 시간을 계산한다. 단계 전환 제어기와 독립적이며 관측 및 보상 사양을 변경하지 않는다. 목표 접근에서 EEF 기울기와 파지 미끄러짐, 개방 중 큐브 이동은 남은 제어 과제다.

## 4. 새 환경 설계 및 구현 현황

기본 Gym 환경은 단일 큐브 장면, 준비 자세에서의 `reset()`, 정지 명령을 유지하는 물리 스텝과 렌더링을 제공한다. 추가 진단은 정책 Action 공간과 분리된 호출로 가능하다. 아래의 전체 제어와 과제 성공 판정은 후속 설계다.

- [pick_place_scene.xml](source_code/models/pick_place_scene.xml)의 목표 box site는 기존 체커의 시각 표면 위에 놓인다. [env.py](source_code/pick_place_sac/env.py)는 YAML과 목표 site의 좌표·크기를 대조하고 원본 `floor`에서 물리 상면 높이를 읽는다.
- 리셋에서 밑면을 판 상면과 일치시키고 선속도·각속도와 시각을 0으로 둔다. 시드별 배치를 그대로 유지하기 위해 리셋 중 물리 안착 스텝을 생략했다. 정확한 접선에서 접촉 목록은 yaw에 따라 달라졌으며 첫 물리 스텝에서는 110개 시드와 16개 경계 사례 모두 판 지지가 확인됐다.
- 기본 환경의 `Discrete(1)` 정지 명령과 `[x, y, z, yaw]` 진단 관측은 초기화·물리 검사에 사용한다. 정책용 입력·출력 정의는 [INTERFACE.md](INTERFACE.md)의 합의 후 적용한다. 30초 제한은 정지 물리 스텝에 적용했고, 2초 유지값은 성공 판정 구현을 위해 기록했다. 개폐각, EEF 높이, 이동 스케일은 [pick_place_config.yaml](source_code/pick_place_config.yaml)에서 미결로 표시했다.

### 장면·초기화·제어

1. `source_code/models/pick_place_scene.xml`을 기존 장면과 같은 디렉터리에 추가한다. `physicai_arm.xml`을 포함하고 베이스 장면에 필요한 소재·렌더 설정을 선언한다. `object_cube` 자유 관절과 25 mm box는 유지하며 새 장면에는 `target_cube`·그 자유 관절·충돌 geom을 넣지 않는다. 판 위 목표는 절반 크기 `(0.025, 0.025)`의 평평한 box site로 표시하고, 판정 범위는 `base_link` 설정에서 읽는다. 렌더 테두리와 판정 범위를 일치시킨다.
2. `reset(seed=…)`에서 Gym RNG로 중심 X/Y/yaw를 각 범위에서 균일 샘플링한다. Z는 판 상면 + 반변을 기준으로 두고, 필요하면 로봇이 정지·비접촉인 상태에서 자연 안착 후 타이머를 시작한다. `baseframe` 위치·회전으로 월드에 옮기고 yaw 회전도 프레임에 맞춰 합성한다. 자유 관절 자세 직접 기록은 초기 배치에만 쓴다. 배치가 준비 자세와 충돌하면 원인을 기록하고 준비 자세부터 점검한다. Seed 0~9에서 유리한 배치로 다시 뽑는 방식은 피한다.
3. SAC의 정규화 ΔXYZ를 SI 단위로 변환하고 현재 제어점에 더한다. 첫 시제품은 기존 XY `±8 mm`, Z `±5 mm`, 25 서브스텝을 후보로 삼되 작업공간·한 Step 이동량·속도 제한은 파지 실측 뒤 동결한다. 손목 자세와 그리퍼는 단계 제어기가 요청한다. 초기에는 보정한 flex/roll 목표를 주고 그 손목 설정에서 위치 IK를 다시 푸는 방식부터 시험한다. 위치와 선택한 자세 성분을 동시에 만족해야 하면 5개 팔 관절의 Jacobian으로 위치, yaw, 필요한 기울기 성분만 푼다. 임의의 6자유도 자세 도달은 전제하지 않는다. 각도·속도·목표 변화량 제한은 로봇 명령 적용부에 둔다.
4. 개폐, 손목, 팔 모두 위치 actuator에 목표를 쓰고 `mj_step()`의 접촉과 중력으로만 큐브가 움직이게 한다. 제어 실패나 추정 불능이면 규칙 제어기가 보류 또는 종료한다. 가짜 파지, 큐브 자세 덮어쓰기, 용접·부착·접착 제약을 통한 물리 고정은 사용하지 않는다.

### 파지·배치·시간 판정

| 판정 | 제안 알고리즘과 로그 |
| --- | --- |
| 파지 성립 | 대상 geom–고정 턱과 대상 geom–이동 턱의 **각각 활성 접촉**을 같은 구간에서 확인한다. `data.contact`의 geom 쌍을 양방향으로 검사하고, 접촉 제약/법선력을 이용해 근접 후보와 실제 힘 전달을 구분한다. 접촉 위치·법선이 서로 눌러 주는지와 지속 서브스텝 수를 기록한다. 단일 턱, 작업판, 손목 개입은 양쪽 파지 증거에서 제외한다. 힘·지속 기준은 학습 없는 테스트로 정한다. |
| 실제 리프트·운반 | 파지 뒤 밑면 네 점의 최저 Z가 작업면 + 리프트 여유를 넘고 `object_cube_geom`–`floor` 지지가 끊긴 상태를 일정 시간 확인한 뒤 리프트를 기록한다. 이후 파지가 유지되고 큐브가 들린 상태에서 목표 쪽으로 운반됐다는 증거를 별도로 남긴다. 목표 위에서 제어하에 하강해 다시 판이 지지할 때 놓기를 기록하고 개방한다. 옆으로 밀기, 손 뗀 뒤 낙하·미끄러짐이 만들어 낸 도착만으로 순서를 채울 수 없다. |
| 밑면 꼭짓점 | 큐브 box 로컬 좌표의 `(±0.0125, ±0.0125, -0.0125)` 네 점을 geom 회전·이동으로 월드에 옮기고 `baseframe` 역변환을 적용한다. 네 점 모두 X `[0.365, 0.415]`, Y `[-0.025, 0.025]`면 볼록한 밑면 전체가 사각형 안에 든다. 실제 회전행렬을 사용하고 직립 조건과 밑면 높이도 확인해 옆으로 넘어졌거나 뒤집힌 큐브를 통과시키지 않는다. 예를 들어 yaw 45°에서 중심 X 0.400 m인 큐브는 꼭짓점 X가 약 0.41768 m라 실패한다. |
| 판 지지·완전 해제 | 워크스테이션 시각 mesh나 테두리와 구분해 `floor` 접촉과 지지력, 밑면 높이 및 자세를 확인한다. 해제는 개방 명령 이후 실제 관절이 보정한 개방 허용범위에 있고, 큐브와 어느 로봇 충돌 geom 사이에도 활성 접촉이 없는 상태다. 필요 시 손을 후퇴시켜 이탈 여유를 확보한다. 진동 판단에는 검증된 경우에만 미세 속도 허용값을 추가한다. |
| 연속 2초·30초 | 제어 1회마다 가산하지 않고 `data.time` 기준으로 매 물리 서브스텝의 조건을 검사한다. 파지·리프트·운반·놓기 이력에 더해 현재 영역 포함·판 지지·완전 해제가 처음 동시에 성립한 시각부터 유지 시간을 잰다. 하나라도 끊기면 유지 시작 시각을 지운다. 30초 경계에서 먼저 당해 샘플의 물리 실패 및 전체 성공 조건을 확인한다. 유효 성공이 30.0초에 완료되면 `terminated=True`, 그 시점까지 미완료면 `truncated=True`, `end_reason=time_limit`이다. 30초 이후 샘플로 성공을 판정하지 않도록 마지막 서브스텝을 제한한다. |
| 실패·진단 | 큐브 작업판 이탈, 통제 불능 낙하/전복, 허용하지 않은 충돌, 일정 횟수 이상 연속 IK 실패 등 에피소드 종료 후보를 구분한다. 재파지 허용 여부와 실패 임계값은 합의한다. 복구 가능한 검출 가림을 즉시 물리 실패로 집계하지 않는다. `info`에 `phase`, `end_reason`, `sim_time_s`, `hold_time_s`, `max_hold_time_s`, 파지/리프트/놓기·해제 시간, 양쪽 접촉·바닥 지지·영역 검사, IK 오차, 보상 항을 기록한다. |

접촉 필드 및 힘 계산 API 근거는 [MuJoCo 접촉 자료형](https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjcontact)이다. 평가 상태와 정책 입력의 경계는 [INTERFACE.md](INTERFACE.md)에 정리한다.

## 5. 보상·학습 실험 제안

- 기본 보상은 단계별 위치 목표까지의 거리 감소를 공통 위치 오차 형식으로 계산한다. 접근은 파지 준비 위치, 리프트는 목표 높이, 운반은 목표 XY에 대응하는 waypoint, 하강은 놓기 위치를 사용한다. 성공 보너스, 실패·30초 초과 페널티와 시간/행동 페널티는 두 실험에 공통 적용하고 종료 타입과 별도로 지급한다.
- 개선 보상은 접근에서 보정된 파지점·yaw/기울기 오차를, 리프트에서 큐브 밑면 높이를, 운반에서 큐브 중심 XY를, 하강·해제에서 네 꼭짓점의 영역 초과 거리와 놓기 높이를 추가하거나 가중한다. 한 제어 Step의 전후 차이는 같은 단계·기준점에 대해 계산해 단계 변경 자체의 보상 급등을 피한다. 반복 개폐나 재전환을 이용한 보상 누적을 사례 시험한다.
- 우선 비교에서는 관측·명령 규칙·물리 설정·배치/학습 seed·SAC 하이퍼파라미터·학습량·평가 규칙·모델 선택 절차를 맞추고 보상만 바꾼다. 검증 seed와 제출 seed 0~9를 구분하고, 보고할 최종 모델과 설정을 고정한다. 성공 수와 실패 단계, 파지·리프트·완전 해제율, 성공 시간·최대 유지 시간, 종료 시 영역 초과량을 함께 기록한다. 정책 관측에 없는 MuJoCo 상태를 보상에 쓰는 경우 학습용이라는 점과 사용 항목을 기록한다.

## 6. 제안 디렉터리

```text
source_code/
├── config.yaml                     기존 Push 설정
├── run_on_cpu.py                   기존 Push 진입점
├── models/
│   ├── robot.xml, physicai_arm.xml, push_scene.xml, assets/   제공 원본
│   └── pick_place_scene.xml        신규 장면
├── week12_sac/                     기존 Push 패키지
├── pick_place_config.yaml          신규 배치·제어·학습 설정
├── pick_place_sac/
│   ├── env.py, success.py          물리 환경과 성공·종료 검사
│   ├── diagnostics.py, diagnose_grasp.py, diagnose_place.py   로컬 물리 진단
│   ├── observation.py, reward.py   공통 정책 입력과 비교 보상
│   ├── phase_control.py            팀 단계 제어기 연결 경계
│   ├── inspect_environment.py, visualize.py
│   └── train.py, evaluate.py
└── outputs/pick_place/             실행별 설정·정책·로그와 영상
```

`models/`에 새 장면을 나란히 두면 `meshdir="assets"`와 기존 Windows 모델 로더 방식의 상대 경로를 활용할 수 있다. 새 패키지에서 검증한 뒤 공통 로직 분리는 필요할 경우에만 검토한다. 기존 의존성으로 시작한다. 구체적인 구현 순서와 통과 조건은 [TASKS.md](TASKS.md)에 있다.
