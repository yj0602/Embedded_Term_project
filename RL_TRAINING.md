# A 담당 SAC 학습 실험

초기 기준 커밋은 `f611985d236374a649d9341635c4ee9f674abbeb`이다. 학습 소스는 `d8f90fffaac60f775bd08763d28865e307b6b103`에 고정했다. 작업 중 B의 인식 어댑터와 C의 실물 기록·Dry-run이 들어간 최신 `main` `6d820be`를 실험 브랜치에 반영했다. 33D Observation과 6D Action의 순서·단위·정규화, B·C 코드와 기존 Push 환경, MuJoCo 자산 및 공식 `PlacementTracker`를 유지했다. 학습의 각 스텝은 SAC가 낸 팔·손목·그리퍼 Action을 실행한다. 스크립트와 MuJoCo 정답 자세는 물리 진단 또는 보상·성공 판정에 사용한다.

## 제어 주기

MuJoCo 적분은 2 ms에 고정했다. SAC 간격 10·20·40·50 ms는 각각 5·10·20·25 적분 tick이다. 실험용 프로필에서 원래 증분을 25 ms의 기준값으로 해석하고 각 주기에 비례해 증분을 환산했다. 모든 비교에서 TCP 명령의 축별 제한은 0.32·0.32·0.20 m/s이다. 팔의 세 관절은 각 4.8 rad/s, 손목 roll 3.2 rad/s, flex 4.0 rad/s, 그리퍼 목표 변화는 3.2 rad/s이다. 그리퍼 절대 범위는 그대로다.

같은 물리 시간에 정의한 중앙 배치 참조 경로를 각 간격에서 샘플링했다. 동일한 상한은 **명령 변화율**에 적용한다. Actuator의 순간 속도, 원상 복귀, 접촉 중 추종은 MuJoCo에서 계산하므로 실제 속도는 조건에 따라 달라진다. 최대 TCP·손목 표본 속도와 관절 명령 대비 실제각 RMS를 따로 기록했다. 접촉은 20·40·50 ms에서 각각 12.82·11.48·12.50초의 운반 중 끊겼다. 10 ms에서 확인한 경로가 성공해 본 학습에도 10 ms를 사용했다. [주기 비교 CSV](source_code/experiments/rl_training_20261201/cadence.csv)

| SAC 주기 | 중앙 배치 | 수행 시간 | IK 수락률 | 관절 추종 RMSE | 양쪽 접촉 상실 횟수 |
| --- | --- | ---: | ---: | ---: | ---: |
| 10 ms | 성공 | 19.382 s | 100% | 0.00160 rad | 0 |
| 20 ms | 시간 초과 | 30.000 s | 100% | 0.00132 rad | 1 |
| 40 ms | 시간 초과 | 30.000 s | 100% | 0.00190 rad | 1 |
| 50 ms | 시간 초과 | 30.000 s | 100% | 0.00230 rad | 1 |

각 간격에서 별도로 512 전이·384회 갱신을 실행해 CPU 학습 처리량을 측정했다. 10·20·40·50 ms 순서로 초당 전이는 20.87·17.44·12.81·10.03, 실제 초당 물리 시간은 0.21·0.35·0.51·0.50 s였다. 본 학습 두 프로세스가 함께 실행된 계측이고, 간격별 학습 성공률을 비교하기에는 표본이 짧다. [학습 처리량 CSV](source_code/experiments/rl_training_20261201/cadence_learning_rates.csv)

각 행은 한 번의 진단이다. 명령 지연은 0으로 고정했다. `policy_control_training.yaml`의 `timing.measured_hardware_period_s`와 `measured_hardware_latency_s`는 C가 측정한 값을 기록할 자리다. 시뮬레이션에서 재현하려면 `control_period_s`와 `timing.command_latency_s`를 2 ms의 정수배로 명시한다. 지연은 정책 Action이 들어온 시점부터 로컬 IK로 변환할 때까지의 지연이다. 통신 지터, 카메라 처리 지연, 모터 자체 지연을 뜻하지 않는다.

10 ms 실험 프로필의 실제 최대 증분은 XYZ `[3.2,3.2,2.0] mm`, roll `0.032 rad`, flex `0.040 rad`, 그리퍼 목표 변경 `0.032 rad`다. 같은 6D 배열이라도 기존 확인용 ZIP의 증분과 다르다. 학습 ZIP 내부와 `run.json`에 제어 설정 해시와 학습 소스 해시를 저장했다. 평가와 Dry-run은 새 ZIP의 제어 설정 일치를 검사한다. [실험 설정](source_code/policy_control_training.yaml) · [실물 인터페이스](INTERFACE.md)

## 운반 중 미끄러짐

Seed 2·3·4·5·9 각각의 기존 초기 위치·yaw로 7조건을 실행했다. 질량·마찰·Actuator 힘과 모델 파일을 유지했다. 깊이는 파지 TCP 후방 오프셋 14→16 mm, 손목은 운반 flex +0.05 rad, 그리퍼는 운반 목표 0.055→0.065 rad만 바꿨다. 속도와 가속도는 별도의 사다리꼴 기준과 비교했다. `slower`는 보간 좌표의 최대 속도를 30% 낮추고 기준 가속도를 유지했다. `less_acceleration`은 기준 최대 속도를 유지하고 가속도를 절반으로 낮췄다. 두 조건 모두 운반 시간은 달라지고, 관측된 TCP 속도·가속도는 관절 보간과 동역학의 영향을 받는다.

| 조건 | 전체 성공 | 운반을 끝낸 배치 |
| --- | ---: | ---: |
| 기존 | 0/5 | 0/5 |
| 파지 깊이 | 0/5 | 0/5 |
| 손목 flex | 0/5 | 1/5 |
| 그리퍼 목표 | 0/5 | 1/5 |
| 사다리꼴 기준 | 0/5 | 2/5 |
| 속도 감소 | 1/5 | 1/5 |
| 가속도 감소 | 0/5 | 0/5 |

속도 감소에서 Seed 3이 19.732 s에 성공했다. Seed 2의 일부 조건과 사다리꼴의 Seed 9는 운반을 마쳤으나 하강에서 접촉을 잃었다. 이 결과로 특정 파라미터를 모든 배치에 적용할 근거는 부족하다. 접촉 상실 직전까지의 양쪽 턱 법선력, TCP 좌표계의 큐브 이동, 손목 각도와 그리퍼 목표·실제각을 보관했다. [조건별 결과](source_code/experiments/rl_training_20261201/transport.csv) · [운반 표본](source_code/experiments/rl_training_20261201/transport_carry.csv)

## 학습과 평가 방법

초기 확인은 20 ms에서 3,200 전이와 3,072회 갱신으로 실행했다. 중앙 고정 배치의 완료 에피소드에서 파지·리프트가 나오지 않아 초기 확인 수준으로 판단했다. 본 비교는 성공 진단이 재현된 10 ms에서 각 40,000 전이로 실행했다. 학습 seed는 12, 시작 위치는 `(0.300, 0, 0)`이다. Basic·Shaped의 네트워크, 학습량, 임계 스텝과 배치 분포를 동일하게 설정했다.

| 누적 학습 스텝 | 다음 reset부터 적용할 초기 배치 |
| ---: | --- |
| 0 | X 0.300 m, Y 0 m, yaw 0 |
| 9,000 | 시작점 기준 ±6 mm, ±12 mm, ±10° |
| 18,000 | 시작점 기준 ±17 mm, ±34 mm, ±45° |
| 27,000 | 공식 X 0.270–0.330 m, Y ±60 mm, yaw ±π |

Basic은 기존 거리 보상을 사용한다. 실험용 Shaped는 기존 자세·과정 보상에 14 mm 후방 파지점 오차 감소와 최초 지지·해제 보상을 더한다. 파지점은 보상 계산용이며 Action 생성에는 전달되지 않는다. 실패율이 높은 상태에서도 동일한 배치 스케줄을 적용해 분포 차이가 보상 비교를 흐리지 않도록 했다.

개발용 선택은 Seed 12000–12001의 결정론적 에피소드에서 수행한다. 성공률을 우선으로 최종 단계 달성률과 목표 거리를 비교해 `policy_best.zip`을 남긴다. 최종 Seed 0–9는 선택이 끝난 뒤 같은 Basic 평가 점수와 공식 성공 판정으로 비교한다. 두 정책의 전체 성공, 양 턱 파지, 리프트, 운반, 지지·해제, 요청 중 IK 거부 비율과 보상별 합계를 기록한다. 접촉 상실률은 공중 양 턱 파지를 경험한 에피소드 중 양측 접촉을 잃은 비율이다. 분모가 0이면 미정으로 기록한다.

## 본 학습 결과

| CPU, Seed 12 | Basic | Shaped |
| --- | ---: | ---: |
| 전이 / 갱신 | 40,000 / 39,000 | 40,000 / 39,000 |
| 완료 에피소드 및 성공 | 13 / 0 | 13 / 0 |
| 양 턱 파지 / 리프트 | 1 / 0 | 1 / 0 |
| IK 거부율, 완료 에피소드 | 35.58% | 23.78% |
| 평균 학습 Return | −28.22 | −31.54 |
| 평균 길이 / 물리 시간 | 3,000 / 30 s | 3,000 / 30 s |
| 검증 제외 초당 전이 | 37.25 | 38.21 |
| 개발 시드에서 선택된 체크포인트 | 40,000 | 20,000 |

완료 에피소드의 초기 분포는 고정·근거리·중거리 각 3개와 공식 분포 4개다. 두 실행에서 이 13개의 실제 시작 좌표와 yaw도 일치했다. 40,000번째 스텝에 미완료 에피소드가 하나씩 남았다. Shaped의 완료 에피소드에서는 IK 거부가 줄었으나 양 턱 파지 횟수나 리프트가 개선되지는 않았다. 보상 함수가 달라 학습 Return을 직접 비교하기 어렵다.

### 공식 Seed 0–9 결정론적 평가

| 개발용 선택 이후 동결한 정책 | Basic | Shaped |
| --- | ---: | ---: |
| 성공 / 양 턱 파지 / 리프트 | 0/10 / 0/10 / 0/10 | 0/10 / 0/10 / 0/10 |
| 운반 / 지지 하강 / 해제 | 0/10 / 0/10 / 0/10 | 0/10 / 0/10 / 0/10 |
| IK 거부율 | 82.19% | 0.00% |
| 간섭이 기록된 스텝 비율 | 20.05% | 43.86% |
| 물리 시간 / 길이 | 30 s / 3,000 | 30 s / 3,000 |
| 공통 Basic 평균 Return | −36.23 | −71.60 |
| 최종 큐브–목표 평균 거리 | 89.90 mm | 82.21 mm |
| 시간 초과 | 10/10 | 10/10 |

두 정책 모두 공중 파지가 없어서 공식 평가의 운반 접촉 상실률은 미정이다. 접촉 상실은 파지가 성립한 물리 진단에서 별도로 검증했다. Basic의 주된 관측 문제는 높은 IK 거부였고, Shaped의 주된 관측 문제는 높은 간섭과 양 턱 파지 미달이었다. 한 학습 seed의 결과에서 성공률 향상을 입증하지 못했다. **두 정책 모두 실물 구동용으로 전달할 수 없다.** 아카이브는 시뮬레이션과 Dry-run에서 사용할 수 있다. [보상 비교 JSON](source_code/experiments/rl_training_20261201/comparison.json) · [Basic 시드별 평가](source_code/experiments/rl_training_20261201/basic/official_episodes.csv) · [Shaped 시드별 평가](source_code/experiments/rl_training_20261201/shaped/official_episodes.csv) · [정책·설정·학습 로그](source_code/experiments/rl_training_20261201/README.md)

최신 B·C 소스 반영 후 자동 테스트 72개가 통과했다. 기존 Push 검사와 33D·6D 확인용 ZIP Dry-run도 통과했다. 학습 소스 커밋 이후 평가 로그의 NumPy 접촉 카운트를 JSON 기본 타입으로 변환했다. Action 및 모델 파라미터는 이 변경의 영향을 받지 않는다. C의 기존 오프라인 재생기는 스텝당 고정 증분을 사용한다. 동봉한 새 두 ZIP의 실험 프로필은 A의 Dry-run으로 검증했다. [팀 프로필 호환 범위](INTERFACE.md)

## 실행

프로젝트 루트의 PowerShell에서 시작한다. 실행 폴더 이름은 기존 결과와 겹치지 않게 지정한다.

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location .\source_code
& $python -B -m pick_place_sac.study cadence --out outputs/rl/cadence_equal_rates
& $python -B -m pick_place_sac.study transport --out outputs/rl/transport
& $python -B -m pick_place_sac.train --policy-config policy_control_training.yaml --reward-mode shaped --control-period-s 0.020 --steps 3200 --run-dir outputs/rl/pilot
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
foreach ($period in @('0.010', '0.020', '0.040', '0.050')) {
  $ms = [int](1000 * [double]$period)
  & $python -B -m pick_place_sac.train --policy-config policy_control_training.yaml --reward-mode basic --control-period-s $period --steps 512 --run-dir "outputs/rl/throughput_${ms}ms"
}
foreach ($mode in @('basic', 'shaped')) {
  $run = "outputs/rl/train_$mode"
  & $python -B -m pick_place_sac.train --config pick_place_rl_experiment.yaml --policy-config policy_control_training.yaml --reward-mode $mode --run-dir $run
  if ($LASTEXITCODE -ne 0) { break }
  & $python -B -m pick_place_sac.evaluate --run-dir $run --policy "$run/policy_best.zip" --reward-mode basic --spawn-mode random --seed 0 --episodes 10 --output-dir "$run/official"
}
& $python -B -m experiments.export_rl_training --source outputs/rl --dest outputs/rl/archive
```

10,000 스텝 간격의 모델·리플레이 버퍼와 TensorBoard는 실행 폴더에 보존한다. 실패하면 마지막 저장 파일, 완료 에피소드 CSV, `policy_interrupted.zip`을 확인한다. 새 실행은 기존 로그 폴더를 덮어쓰지 않는다. [SB3 체크포인트](https://stable-baselines3.readthedocs.io/en/v2.8.0/guide/callbacks.html#checkpointcallback)

## 성능 기반 파지 Curriculum (진행 중)

기존 두 정책을 중앙 고정 배치에서 다시 재생했다. Basic은 IK가 94.7% 거부되어 팔이 멈췄다. Shaped는 큐브에 가장 가까울 때 기울기가 86°였고, 충돌로 기록된 827스텝은 모두 작업판이 아닌 shoulder–wrist 자기 충돌이었다. 두 정책 모두 파지 이전의 접근·정렬에서 실패했다.

`train_grasp`는 여섯 단계를 개발용 Seed 22000대 평가로만 승급한다. 결정론적 평가를 통과하고 전체 통과율이 75% 이상인 평가가 두 번 연속 나와야 한다. 1~3단계는 짧은 시간 제한과 목표 달성·지속 충돌·IK 정체·큐브 밀림 종료를 쓴다. 4~6단계는 공식 30초와 `PlacementTracker`를 그대로 쓴다. 모든 단계에서 SAC가 낸 6D Action만 실행하며 33D Observation은 바뀌지 않는다.

| 보상 문제 | 수정 |
| --- | --- |
| 파지 높이를 작업판에서 재서 큐브를 들면 접근 보상이 줄었다 | 큐브 밑면 기준으로 측정 |
| 내려놓고 열면 파지·리프트 점수를 되돌려 냈다 | 지지 하강 이후 potential을 고정하고 목표 위에서는 리프트 점수 유지 |
| 시작 높이에서 큐브로 수평 접근하도록 유도했다 | 큐브 위 정렬 이후에만 하강 보상 |
| 하강 이득(2.3)보다 큐브 밀림 비용(5)이 커서 호버링했다 | 하강·닫기 보상을 분리하고 강화 |

상태 potential의 변화량만 보상하므로 접촉이나 개폐를 반복해도 점수가 쌓이지 않는다. 마찰·질량·구동력은 바꾸지 않았다.

새 보상에서 40 ms gSDE 실행은 18,000·24,000 스텝에 1단계를 100%로 통과했다. 2단계 파지는 아직 성공하지 못했다. 40 ms 프로필은 초당 명령 한계를 10 ms와 같게 환산했지만 학습 ZIP은 제어 설정 해시가 다르므로 10 ms 정책과 교체해 쓸 수 없다. 앞선 주기 비교에서 40 ms 참조 경로는 운반 중 접촉을 잃었으므로 4단계에서 다시 확인해야 한다. [실험 기록](source_code/experiments/grasp_curriculum_20261201/README.md)

### 실행과 재개

`source_code`에서 실행한다. `--run-dir`은 새 이름이어야 한다.

```powershell
& $python -B -u -m pick_place_sac.train_grasp --control-period-s 0.04 --run-dir outputs/rl/grasp_new
& $python -B -u -m pick_place_sac.train_grasp --resume outputs/rl/grasp_new --run-dir outputs/rl/grasp_next --steps 240000
# 리플레이 버퍼 없이 Git의 정책에서 2단계를 시작한다.
$run = 'experiments/grasp_curriculum_20261201/v3_sde40'
& $python -B -u -m pick_place_sac.train_grasp --resume $run --policy "$run/policy_resume.zip" --stage 2 --run-dir outputs/rl/grasp_git --steps 240000
```

### MuJoCo 시각화

```powershell
& $python -m pick_place_sac.visualize --preset shaped --hold
& $python -m pick_place_sac.visualize --policy experiments/grasp_curriculum_20261201/v2_sde40/stage_1_passed.zip --stage 1 --episodes 3
& $python -m pick_place_sac.visualize --preset basic --spawn random --seed 22003 --speed 2 --record outputs/rl/basic.mp4
& $python -m pick_place_sac.visualize --diagnostic --speed 2
```

Space 일시정지, R 다시 시작, N 다음 에피소드, 위·아래 화살표로 속도를 조절한다. `--diagnostic`은 학습 정책이 아닌 스크립트 성공 동작이다. 시각화는 로봇에 연결하지 않는다.
