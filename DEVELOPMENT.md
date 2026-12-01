# 12주차 Push 시뮬레이션 개발환경

검증 기준일은 2026-11-29(KST)이다. Windows x64 26H2, 빌드 `26300.10075`에서 기존 CPython `3.12.2`(64비트)를 사용한다. 활성화 전의 `python`은 Microsoft Store 별칭으로 해석돼 가상환경 생성에는 `py -3.12`를 사용했다.

## 원본과 디렉터리

상위 디렉터리의 `week13 (2).zip`에서 `12주차 제공파일/` 아래의 `lecture.md`, `practice.md`, `source_code/`를 추출했다. 추출 당시 ZIP 내부 파일 329개의 SHA-256이 모두 일치했다. 로컬 Git은 `main`으로 초기화했다.

```text
Term_project/
├── .git/
├── .gitignore
├── .venv/
├── .vscode/settings.json
├── DEVELOPMENT.md
├── lecture.md
├── practice.md
└── source_code/
    ├── requirements.txt
    ├── config.yaml
    ├── run_on_cpu.py
    ├── models/
    │   ├── push_scene.xml
    │   ├── physicai_arm.xml
    │   ├── robot.xml
    │   └── assets/                # 자산 313개, gripper_collision/ 297개 포함
    └── week12_sac/
        ├── env.py, observation.py, reward.py
        ├── inspect_environment.py, train.py, evaluate.py
        └── visualize.py, visualization.py
```

`lecture.md`는 세 가지 무작위 배치, 38차원 관측, 행동 전후 좌표를 사용하는 보상 및 평가 기준을 설명한다. `practice.md`는 초기 장면, 보상 합계 검사, Windows 단일 CPU 실행, 5,200 Step 확인 학습과 평가 절차를 안내한다. `week12_sac`는 `__init__.py`가 없는 Python 네임스페이스 패키지다. `config.yaml`은 초기 배치, 로봇 자세, XYZ 제어 범위, 종료 조건과 학습·평가 옵션을 정의한다. 보상 계수는 `reward.py`에 있다.

Push 실행 장면은 `push_scene.xml`이며 `physicai_arm.xml`을, `physicai_arm.xml`은 `robot.xml`을 포함한다. 로봇, 그리퍼 충돌, 작업대 메시는 `<compiler meshdir="assets"/>`를 통해, 작업면 텍스처는 `assets/work_sheet_black.png`를 통해 참조한다. 참조된 자산 313개와 제공 XML 3개는 ZIP 원본과 바이트 단위로 동일하다. Git 제외 규칙은 `.venv`, Python 캐시, 임시 파일, 체크포인트, TensorBoard 및 `source_code/outputs/`에 적용한다. 제공 모델 XML과 assets는 Git에 추가할 수 있는 상태다.

## 가상환경과 설치

VS Code에서는 `Term_project`를 열면 `.vscode/settings.json`이 `${workspaceFolder}/.venv/Scripts/python.exe`를 기본 인터프리터로 지정한다. 기존에 선택한 인터프리터가 표시되면 `Python: Select Interpreter`에서 같은 경로를 선택한다. 다음 명령은 프로젝트 루트의 PowerShell에서 실행한다.

```powershell
py -3.12 -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install --no-cache-dir 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-cache-dir -r .\source_code\requirements.txt
python -m pip check
```

활성화 스크립트 실행이 차단된 경우 `python` 대신 `& '.\.venv\Scripts\python.exe'`를 사용한다. 이번 작업에서는 기본 샌드박스의 PyPI 및 PyTorch 인덱스 접속에 `ProxyError`와 `No matching distribution found`가 발생했다. 공식 인덱스에서 휠을 임시 디렉터리 `.venv/wheels`에 내려받아 가상환경에 오프라인으로 설치했다. 설치 후 임시 휠을 삭제했다. 아래 명령을 다시 실행하면 휠을 새로 내려받는다.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip --isolated download --no-deps --no-cache-dir --retries 1 --timeout 15 --dest .\.venv\wheels --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1'
& $python -m pip --isolated download --only-binary=:all: --no-cache-dir --retries 1 --timeout 20 --dest .\.venv\wheels --index-url https://pypi.org/simple -r .\source_code\requirements.txt '.\.venv\wheels\torch-2.9.1+cpu-cp312-cp312-win_amd64.whl'
& $python -m pip install --no-index --find-links .\.venv\wheels -r .\source_code\requirements.txt
& $python -m pip check
```

고정 버전에 해당하는 Windows x64용 Python 3.12 휠이 제공된다. Stable-Baselines3 2.9.2의 문서는 Python 3.10 이상과 PyTorch 2.8 이상을 요구한다. 사용한 PyTorch CPU 휠의 `2.9.1+cpu`는 `requirements.txt`의 `torch==2.9.1` 조건을 충족한다. [SB3 2.9.2 설치 문서](https://stable-baselines3.readthedocs.io/en/v2.9.2/guide/install.html) · [PyTorch 이전 버전 설치 명령](https://pytorch.org/get-started/previous-versions/) · [MuJoCo 3.11.0 배포 파일](https://pypi.org/project/mujoco/3.11.0/#files)

| 패키지 | 설치 및 import 확인 버전 |
| --- | --- |
| NumPy | `1.26.4` |
| Gymnasium | `1.3.0` |
| MuJoCo | `3.11.0` |
| PyYAML | `6.0.3` |
| Stable-Baselines3 | `2.9.2` |
| PyTorch | `2.9.1+cpu` |
| TensorBoard | `2.20.0` |
| OpenCV | `4.11.0.86` |

`pip check`에서 의존성 문제가 없었고 PyTorch CPU 텐서 연산을 확인했다. Windows에서 Intel Arc 그래픽 어댑터를 확인했다. `nvidia-smi`는 발견되지 않았고, 설치된 PyTorch에서 `torch.version.cuda=None`, `torch.cuda.is_available()=False`, `torch.cuda.device_count()=0`, `torch.xpu.is_available()=False`였다. `Get-CimInstance Win32_VideoController`가 권한 오류를 반환해 그래픽 어댑터는 Windows 레지스트리에서 조회했다.

## 실행 방법

프로젝트 루트에서 가상환경 Python의 절대 경로를 먼저 저장한다. `run_on_cpu.py`는 Windows 프로세스를 허용된 논리 CPU 하나에 고정하고 `--mode`에 해당하는 모듈에 나머지 인자를 전달한다. `--cpu-core` 생략 시 허용된 번호 중 가장 큰 값을 사용한다. 이번 검사에서는 CPU 21을 사용했다.

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location .\source_code
& $python -X faulthandler -u .\run_on_cpu.py --mode inspect --reset-only
& $python -X faulthandler -u .\run_on_cpu.py --mode inspect
& $python -m week12_sac.visualize --seed 12
# 시각화 창에서 Q 또는 Esc를 눌러 닫는다. R은 새 배치를 뽑는다.
```

`visualize`에 `--run`이나 `--policy`를 생략하면 정책 없이 초기 배치를 표시한다. `run_on_cpu.py`와 각 모듈의 `--help`로 다음 인자를 확인했다.

| 진입점 | 인자 |
| --- | --- |
| `run_on_cpu.py` | `--cpu-core`, `--mode {train,evaluate,visualize,inspect}` |
| `week12_sac.inspect_environment` | `--reset-only` |
| `week12_sac.visualize` | `--run`, `--policy`, `--model {best,final}`, `--seed`, `--scenario {straight,diagonal_left,diagonal_right}`, `--delay` |
| `week12_sac.evaluate` | `--run`, `--policy`, `--model {best,final}`, `--episodes-per-scenario`, `--seed`, `--output-dir` |
| `week12_sac.train` | `--run-name`, `--steps`, `--seed`, `--device`, `--threads` |

## 환경 검증 결과

| 검사 | 결과 |
| --- | --- |
| MuJoCo 로딩 | `nq=20`, `nv=18`, 액추에이터 6개, 메시 312개, 텍스처 2개, 카메라 2개 |
| 환경 생성과 Reset | `PushEnv` 생성 및 `straight`, `diagonal_left`, `diagonal_right` 배치 모두 통과. 시드 12의 디폴트 배치에서 초록 `(0.31216, -0.07458, 0.00815)`, 파랑 `(0.37124, -0.05897, 0.00815)`, 제어점 `(0.22500, -0.00000, 0.01500)` m. `base_link` 기준이며 큐브 중심 간 거리는 약 61.1 mm. |
| 초기 로봇 | 관절 6개가 설정한 자세 `[-0.0000521, -0.7671105, 1.5152852, 0, 0, 0.2]` rad로 시작. 움직이는 손끝 위치는 `(0.25390, -0.00152, 0.03492)` m. |
| Observation 및 Action | 각각 `Box(-1, 1, (38,), float32)` 및 `Box(-1, 1, (3,), float32)`. 시드 12의 초기 관측 실측 범위는 `[-0.43952, 1.0]`. |
| Gymnasium API 및 보상 | 공식 `inspect` 진입점의 환경 검사 통과. 고정 Action `[0.5, -0.25, 1.0]`에서 보상 `-0.0094008043`은 세부 항목 합과 일치. |
| 무작위 Action | 시드 12로 5회 실행. 시간 `0 → 0.25 s`, 최대 관절 상태 변화 `0.08040 rad`. 5회 모두 유한한 관측·보상, 보상 항 합산, 물리 시간 증가를 확인. |
| 렌더링 | Top·Front 카메라에서 `640 × 480` RGB `uint8` 프레임을 렌더링했다. 초기 PNG를 `source_code/outputs/environment-check/initial-top.png`, `initial-front.png`로 저장해 확인했다. `visualize --seed 12`의 실제 Top·Front 창을 확인하고 닫았으며 종료 코드는 0이었다. |

한글이 포함된 Windows 절대 경로를 `MjModel.from_xml_path()`에 직접 전달할 때 `ParseXML: Error opening file`이 발생했다. 같은 장면의 상대 경로 로딩은 성공했다. `env.py`의 `_load_model()`은 Windows의 비ASCII 경로에서만 Python으로 XML과 자산을 읽고 MuJoCo의 가상 파일 시스템으로 전달한다. 일반 경로는 기존 직접 로딩을 사용한다.

프로젝트 루트에서도 `PushEnv`를 생성했다. 상대 경로로 직접 로딩한 모델과 가상 파일 시스템을 통해 로딩한 모델에서 형상, 충돌 마스크, 메시 정점·면, 텍스처, 카메라 위치, 초기 관절 상태 배열이 일치했다.

첫 확인 학습에서 `train.py`가 설정에 존재하지 않는 `training["net_arch"]`를 읽어 `KeyError`가 발생했다. 기존 `config.yaml`의 `training.network_architecture`를 SB3의 `policy_kwargs["net_arch"]`에 전달하도록 한 줄을 수정했다. 설정에 지정된 네트워크는 `[128, 128]`이다.

## 확인 학습 및 정책 저장

설정의 `learning_starts=5000` 이후 SAC 갱신과 정책 저장을 확인하기 위해 `practice.md`의 5,200 Step 절차를 사용했다. 실행 위치는 `source_code`다. `env_smoke_20261129_retry`는 이미 사용한 이름이므로 확인 학습을 새로 실행할 때는 고유한 `--run-name`을 지정한다.

```powershell
& $python -X faulthandler -u .\run_on_cpu.py --mode train --run-name env_smoke_20261129_retry --steps 5200 --device cpu --threads 1
Get-Content .\outputs\env_smoke_20261129_retry\metrics.json
& $python -X faulthandler -u .\run_on_cpu.py --mode evaluate --run env_smoke_20261129_retry --episodes-per-scenario 2
```

CPU에서 153.9초 동안 5,200 Step과 경사 갱신 200회를 완료했다. `metrics.json`의 두 카운트를 검사했고 `policy_final.zip`이 생성됐다. 평가 CLI가 최종 정책을 CPU로 다시 불러와 각 배치에서 2 Episode씩 총 6 Episode를 실행했다. 성공은 0/6, 평균 종료 시 큐브 중심 거리는 0.1029 m였다. 확인 학습의 성공률은 저장·로딩 검사를 위한 실행 결과다. `evaluation_final/evaluation_summary.json`과 `evaluation_final/evaluation_episodes.csv`가 생성됐다. 120,000 Step 본 학습은 실행 범위에 포함하지 않았다.

## TODO와 다음 단계

| 파일과 진입점 | 현재 상태와 다음 개발 시 확인할 부분 |
| --- | --- |
| `week12_sac/env.py`의 `MovingJawContactEnv` (`PushEnv` 별칭) | `reset()`에서 배치와 초기 자세를 설정한다. `step()`, `_cubes_touching()`, `_failure_state()`는 현재 Push의 물리 계산과 성공·실패를 담당한다. `_reward_positions()`는 보상에 쓸 좌표를 수집한다. 단일 큐브 배치, 집기·놓기 액션과 종료 조건 설계의 출발점이다. |
| `week12_sac/observation.py`의 `ObservationBuilder.build()` | 로봇 관절, 투영 위치, 상대 정보와 이전 행동을 38차원 관측으로 구성한다. Pick-and-place 관측과 대응하는 `Box`를 함께 정의할 위치다. |
| `week12_sac/reward.py`의 `week12_reward()` | TODO 1에 보상이 구현돼 있다. 행동 전후 좌표로 계산한 접근·진행·방향 항과 시간·행동·성공·실패 항을 반환한다. 기본·개선 보상 비교에 사용할 진입점이다. |
| `week12_sac/train.py`의 `main()` | TODO 2–4에 SAC 생성, `learn()`, 최종 정책 저장이 구현돼 있다. 실험 설정, 체크포인트, TensorBoard 및 학습 지표를 기록한다. |
| `week12_sac/evaluate.py`의 `main()`, `evaluate_model()`, `write_evaluation()` | TODO 5–6에 CPU 정책 로딩과 결정적 행동 예측이 구현돼 있다. 시나리오별 성공률과 에피소드 로그의 기록 위치다. |
| `config.yaml`, `week12_sac/visualization.py` | 실험별 배치·제어·학습 설정과 카메라 오버레이를 검토할 위치다. |

패키지의 모든 Python 파일을 AST로 파싱했고 미구현 예외가 남아 있지 않은 것을 확인했다. TODO 주석을 유지했다.

## Pick-and-place 장면과 기본 환경

2026-11-29(KST)에 [공식 과제 안내](docs/TERM_PROJECT.pdf)와 [7조 계획서](<docs/7조_텀프로젝트_계획서 (1).pdf>)를 다시 확인하고 [TASKS.md](TASKS.md)의 1–2단계를 구현했다. `source_code/models/pick_place_scene.xml`과 `source_code/pick_place_config.yaml`, `source_code/pick_place_sac/`의 독립 환경·검사 CLI, `source_code/tests/test_pick_place_env.py`를 추가했다. 작업 전후 SHA-256으로 제공 모델·자산 316개, 기존 Push 소스·설정과 앞선 검증 결과를 확인했다. `INTERFACE.md`도 그대로 유지했다.

### 실행 명령

프로젝트 루트에서 PowerShell로 실행한다. 이미지 저장 경로는 이후 `source_code` 기준이다.

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location .\source_code
& $python -B -m pick_place_sac.inspect_environment --seed 0 --seed-count 10
& $python -B -m unittest discover -s tests -v
& $python -B -m pick_place_sac.inspect_environment --seed 4 --save-dir .\outputs\pick_place\initial
& $python -B -X faulthandler -u .\run_on_cpu.py --mode inspect
```

### 구현 선택

- `PickPlaceEnv.reset()`은 Gym RNG에서 X·Y·yaw를 각각 한 번 뽑는다. `baseframe` 원점·회전으로 월드 자세를 계산하고 `floor`의 상면에 큐브 밑면을 맞춘다. 작업면 Z는 `−0.0048495945 m`, 초기 큐브 중심 Z는 `0.0076504055 m`다. 초기 선속도·각속도는 0이며 로봇은 기존 준비 자세, 그리퍼는 임시로 `0.2 rad`에 둔다. 초기 비바닥 접촉이 있으면 배치를 다시 뽑기 전에 오류를 보고한다.
- `placement_target`은 시각용 box site다. `base_link` 기준 중심 `(0.390, 0.000) m`, 너비·높이 `0.050 m`이며 체커 표면 위에 표시한다. 장면과 YAML의 치수·좌표를 환경 생성 시 대조한다. 큐브는 기존 질량 `0.011 kg`, 마찰 `1.10 0.02 0.001`, `condim=4`인 25 mm 자유 물체다.
- `step(0)`은 준비 관절 명령을 유지하며 25개의 2 ms 물리 서브스텝을 진행한다. 기본 설정의 600번째 호출에서 30초 시간 제한으로 `truncated=True`를 반환한다. 관측은 점검용 `float64` `[x, y, z, yaw]`이며 제어는 `Discrete(1)`이다. `0.0`은 진단용 중립 반환값이고, 2초 성공 유지 설정은 후속 판정 단계에서 사용할 값이다. 정책 관측, ΔXYZ 스케일, EEF 높이 범위와 개폐각은 미결이다.

### 실행 결과

| 검사 | 확인 결과 |
| --- | --- |
| 모델·좌표 | 자유 큐브 1개, 목표 큐브 0개, `nq=13`, `nv=12`, 액추에이터 6개, 메시 312개, Top·Front 카메라 2개. `baseframe` 월드 원점은 `(0, 0, 0)`이고 축은 월드와 일치했다. |
| 초기 배치 | Seed 0~9 및 추가 Seed 10~109, 총 110개에서 명세 범위, 높이, 초기 속도 0, 비바닥 접촉 없음, 물리 시간 0을 확인했다. 총 126개 배치에서 110개 seed와 16개 경계 사례의 첫 0.05초에 바닥 지지를 확인했다. |
| 재현성과 안착 | Seed 0·4·9·109는 물리 스텝 이후 다시 초기화해도 같은 좌표·yaw·초기 진단값이었다. Seed 0·4·9를 각각 2초간 진행했을 때 최대 축별 XY 변화는 약 `2.05e-10 m`, Z 안착량은 약 `0.096 mm`였다. |
| 목표 표시와 물리 | 테스트에서 큐브를 목표 중심으로 초기화한 뒤 2초간 `floor`만 닿았다. site 표시를 켠 경우와 투명하게 숨긴 경우의 결과 자세가 동일했다. |
| 시간·API | 자동 테스트 7개를 통과했다. `gymnasium.utils.env_checker.check_env(..., skip_render_check=True)`도 통과했다. 점검용 XYZ 공간을 무한 경계로 선언했기 때문에 해당 경고 2건이 출력됐다. 30초에 시간 초과를 확인했다. |
| 렌더링 | Seed 4 Top·Front RGB 프레임 `640 × 480`을 PNG로 저장하고 열어 확인했다. Top에서 초록 큐브와 노란 목표를 확인했다. Front는 원본 손목 카메라 시야에 따라 큐브 일부가 화면 위에 걸린다. 이번 장면의 별도 대화형 GUI 창은 실행하지 않았다. |
| 기존 Push | `run_on_cpu.py --mode inspect`에서 기존 세 배치와 고정 Action을 실행했다. `Gymnasium API and reward sum OK`가 출력됐다. |

Seed 0~109의 실측 범위는 X `[0.270242, 0.329858] m`, Y `[-0.059963, 0.059071] m`, yaw `[-3.015743, 3.020962] rad`였다. 제출용 Seed 0~9의 초기 배치는 아래와 같다. 모든 행의 중심 Z는 `0.0076504055 m`이고 초기 비바닥 접촉은 없었다.

| Seed | X (m) | Y (m) | yaw (rad) |
| --- | ---: | ---: | ---: |
| 0 | 0.308218 | -0.027626 | -2.884148 |
| 1 | 0.300709 | 0.054056 | -2.235811 |
| 2 | 0.285697 | -0.024181 | 1.974339 |
| 3 | 0.275139 | -0.031583 | 1.892963 |
| 4 | 0.326583 | 0.001359 | 2.992327 |
| 5 | 0.318300 | 0.036953 | 0.096293 |
| 6 | 0.302290 | -0.018807 | -0.822675 |
| 7 | 0.307506 | 0.047666 | 1.732184 |
| 8 | 0.289618 | 0.058473 | -1.139073 |
| 9 | 0.322215 | -0.025582 | 0.648099 |

초기 테스트는 기하학적으로 정확히 맞닿은 상태에서도 `reset()` 직후 모든 yaw에서 접촉 목록이 채워진다고 가정해 실패했다. 즉시 바닥 접촉이 기록된 것은 78/110개였다. 리셋 순간에는 기하학적 높이·속도·비바닥 접촉을, 첫 물리 스텝 뒤에는 바닥 지지를 확인하도록 테스트를 수정했다. 이후 110개 Seed와 16개 경계 사례가 통과했다.

이미지는 [Top](source_code/outputs/pick_place/initial/seed-004-top_view.png)과 [Front](source_code/outputs/pick_place/initial/seed-004-front_view.png)에 저장했다.

## 그리퍼 개폐와 물리적 파지·리프트 진단

2026-11-29(KST), Windows Python 3.12.2와 MuJoCo 3.11.0에서 실행했다. 새 [진단 제어](source_code/pick_place_sac/diagnostics.py)는 위치 액추에이터, 기존 방법을 적용한 위치 IK, 접촉 및 큐브 형상 조회를 제공한다. [진단 CLI](source_code/pick_place_sac/diagnose_grasp.py)는 검증용 위치를 `reset(options={"diagnostic_spawn": [x, y, yaw]})`에 전달한다. 옵션을 생략하면 기존 Seed 배치를 사용한다. 리셋 이후 궤적은 액추에이터 명령과 MuJoCo 적분으로 생성했다.

### 모델과 제어 구조

| 확인 항목 | 현재 장면에서 확인한 값 |
| --- | --- |
| 그리퍼 | 이동 턱 `moving_jaw_so101_v1`의 로컬 Z축 hinge `gripper`, Joint ID 5. position Actuator도 `gripper`, ID 5. Joint 범위 `[-0.17453298, 1.74532920]` rad, Actuator Control Range `[-0.17453, 1.74533]` rad, Force Range `[-3.35, 3.35]`. 준비 자세와 Push의 고정 목표는 `0.2 rad`. 실제 턱 측정에서 관절각 증가 방향이 열림이다. |
| 손목 | `wrist_flex` joint/actuator ID 3, joint 범위 약 `[-1.658063, 1.658063]` rad, ctrl `[-1.65806, 1.65806]`. `wrist_roll` ID 4, joint 범위 `[-2.743847, 2.841206]` rad, ctrl `[-2.74385, 2.84121]`. 두 축은 로컬 Z hinge다. `sts3215` position 제어의 `kp=998.22`, `kv=2.731`. |
| 턱 지오메트리 | 고정 body `gripper`의 `fixed_jaw_collision_01`~`178`, 이동 body `moving_jaw_so101_v1`의 `moving_jaw_collision_01`~`119`. 컴파일 값은 턱 `friction=[1, 0.005, 0.0001]`, `condim=3`, `contype=conaffinity=1`. |
| 큐브와 판 | `object_cube_geom` 25 mm, 11 g, `friction=[1.10, 0.02, 0.001]`, `condim=4`. `floor`는 `[0.90, 0.02, 0.001]`, `condim=4`. 값은 개별 geom 설정이며 유효 접촉력을 통해 결과를 확인했다. |
| EEF·파지점 | IK 제어점은 `gripperframe`이고 `moving_fingertip`은 이동 턱에 있어 개도에 따라 움직인다. 개도 0.1 rad 기준 두 패드의 측정 중점은 `gripperframe` 로컬 `(-6.0, 0, 11.322) mm`였다. 중앙 파지에서 쓴 EEF 목표는 큐브 중심에서 집는 방향으로 14 mm 후방이다. 실물 TCP 오프셋과 동일하다는 검증은 남아 있다. |
| IK | Push의 `mj_jacSite` 기반 감쇠 최소제곱과 동일하게 `shoulder_pan/lift`, `elbow_flex` 3축으로 XYZ 위치를 푼다. 진단은 손목 두 목표를 먼저 정해 놓고 별도 `MjData`에서 자세 후보를 계산한 후, 통과한 관절 목표 사이를 부드럽게 보간한다. 서보 응답과 충돌은 실제 물리 실행에서 따로 측정했다. |

모델 근거는 [robot.xml 관절·기준점·충돌 메시](source_code/models/robot.xml#L59), [robot.xml:713 액추에이터](source_code/models/robot.xml#L713), [pick_place_scene.xml:27 큐브](source_code/models/pick_place_scene.xml#L27), [physicai_arm.xml:12 작업판](source_code/models/physicai_arm.xml#L12), [Push 위치 IK](source_code/week12_sac/env.py#L482)다.

### 개폐 측정

준비 목표에서 팔·손목을 유지하고 각 명령마다 0.60초를 진행했다. 기준각 0.1 rad에서 `gripperframe`의 X=-6 mm, Y=0을 지나는 +Z 직선과 양쪽 충돌 메시의 내측 면이 만나는 두 점을 선택했다. 해당 면은 `fixed_jaw_collision_89`, `moving_jaw_collision_105`다. 각 점을 해당 턱 body 로컬 좌표에 저장해 끝단 각도에서도 같은 표면 재질점을 추적했다. 아래 간격은 두 점의 유클리드 거리이며 투영은 EEF +Z 성분이다. 광각에서는 두 점이 X 방향으로도 벌어져 이 거리가 특정 깊이에서의 평행 통과 폭을 나타내지 않는다.

| 명령 (rad) | 실제 (rad) | 표면점 간격 (mm) | +Z 투영 (mm) |
| ---: | ---: | ---: | ---: |
| -0.17453 | -0.1745320 | 8.866 | 8.142 |
| -0.10000 | -0.1000022 | 13.220 | 13.059 |
| 0.00000 | -0.0000025 | 19.812 | 19.800 |
| 0.07500 | 0.0749974 | 24.927 | 24.927 |
| 0.10000 | 0.0999973 | 26.644 | 26.644 |
| 0.20000 | 0.1999971 | 33.522 | 33.522 |
| 0.25000 | 0.2499970 | 36.954 | 36.953 |
| 0.50000 | 0.4999966 | 53.835 | 53.680 |
| 1.00000 | 0.9999965 | 85.041 | 81.788 |
| 1.74533 | 1.7453279 | 121.392 | 98.894 |

정착 후 최대 명령 오차는 약 3.5 μrad였다. 모델의 개방·폐쇄 끝단에 도달했고, 매 2 ms 물리 스텝에서 검사한 빈 손 개폐 중 자기 충돌, 작업판 간섭, 큐브 접촉은 검출되지 않았다. 폐쇄 끝단에서도 위 표면 기준점 사이에는 간격이 남는다.

### 실제 파지와 리프트

- 후보 명령은 작업용 개방 `0.25 rad`, 파지 `0.075 rad`다. 중앙 배치의 목표 EEF는 `(0.271, 0.000, 0.010) m`, 실제는 접근 종료에서 `(0.270874, 0, 0.009837) m`였다. 중앙의 flex는 접근·파지·리프트 순서로 `1.55, 1.313, 1.618 rad`, roll은 `0.047 rad`였다. 4개 시험의 IK 위치 잔차는 최대 약 0.0067 mm, 제어 정착 뒤 파지 EEF 목표 오차는 최대 약 0.254 mm였다.
- 중앙에서 닫힘 명령 후 실제 각은 `0.075225 rad`, 고정/이동 턱 법선력 합은 `3.599/3.593 N`이었다. 이동 및 유지에서 20 ms 간격으로 검사했다. 중앙 유지 중 턱별 최소 합력은 약 `1.520/1.530 N`이고 작업판 법선력은 `0 N`이었다. 마지막 큐브 중심/최저점 Z는 각각 `0.049206 / 0.036522 m`였다.
- 진단 기준은 양쪽 턱에 각각 0.02 N 이상의 실제 접촉력이 있고, 바닥 지지가 없으며, 큐브 최저점이 작업면보다 10 mm 이상 높은 상태를 1초 연속 관측하는 것이다. 최저점은 회전된 box의 8개 꼭짓점 중 가장 낮은 Z와 같다. 10 mm는 기존 0.096 mm 안착 변위보다 충분히 크고 큐브 변 길이보다 낮은 진단 여유다. 미끄러짐은 유지 시작 대비 TCP 좌표계 큐브 중심 변위이며 허용값 3 mm는 25 mm 큐브의 약 12%로 정한 실험 후보값이다. 1초 진단 기준은 최종 과제의 해제 후 2초 유지 조건과 별개다. [MuJoCo 접촉력 API](https://mujoco.readthedocs.io/en/3.11.0/APIreference/APIfunctions.html#mj-contactforce)

| 배치 X, Y (m), yaw | 파지/리프트 flex, roll (rad) | 양쪽 접촉 | 유지 최저 여유 | 유지 중 최대 미끄러짐 | 결과 |
| --- | --- | --- | ---: | ---: | --- |
| 0.285, 0.000, 0° | 1.313/1.618, 0.047 | 있음 | 41.37 mm | 1.15 mm | 1.00 s 유지 |
| 0.275, 0.018, +15° | 1.244/1.551, 0.238 | 있음 | 41.39 mm | 1.22 mm | 1.00 s 유지 |
| 0.295, -0.018, -15° | 1.351/1.658, -0.149 | 있음 | 40.82 mm | 1.16 mm | 1.00 s 유지 |
| 0.321, 0.040, +30° | 1.658/1.658, 0.438 | 있음 | 39.76 mm | 1.19 mm | 1.00 s 유지 |
| 0.285, 0.000, 0°, 과폐쇄 | 1.313/1.618, 0.047 | 폐쇄 때 있음, 리프트 뒤 없음 | -0.096 mm | 해당 없음 | 유지 0 s, 바닥 지지 |

기존 기울어진 자세의 초기 시도에서는 실제 양쪽 접촉을 안정적으로 만들지 못했다. EEF 자세를 더 수직으로 바꾸고 파지 오프셋과 폐쇄 목표를 보정했다. `--negative-control`로 재현한 과폐쇄는 후방 오프셋 `11 mm`와 `-0.08 rad`를 함께 적용한 조건이다. IK는 풀렸으나 닫힘 직후 판 법선력이 약 `8.33 N`에 이르렀고, 리프트에서 두 턱 접촉이 사라졌다. 두 파라미터가 함께 다르므로 개별 영향은 분리하지 않았다.

멀리 놓인 +30° 배치에서 flex 목표가 `1.658 rad`로 상한에 가까웠고 리프트의 EEF 기울기는 수직에서 약 7.4°였다. 정상 네 배치에서 표본으로 검사한 자기 충돌·작업대 간섭은 없었다. 20 ms 사이의 짧은 접촉은 이 기록으로 단정할 수 없다. 목표까지 운반하는 동안의 관절 여유, 놓기 자세와 더 넓은 위치·yaw 범위는 아직 확인이 필요하다.

### 재실행과 산출물

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location .\source_code
& $python -B -m pick_place_sac.diagnose_grasp --video --negative-control
& $python -B -m unittest discover -s tests -v
& $python -B -X faulthandler -u .\run_on_cpu.py --mode inspect
```

`source_code/outputs/pick_place/grasp_diagnostics/`에 [그리퍼 측정 CSV](source_code/outputs/pick_place/grasp_diagnostics/gripper_sweep.csv), [배치별 요약 CSV](source_code/outputs/pick_place/grasp_diagnostics/lift_summary.csv), 배치별 `*-trace.csv`, 각 동작의 Top·Front PNG를 저장했다. [중앙 영상](source_code/outputs/pick_place/grasp_diagnostics/central.mp4)은 두 카메라를 합친 1280 × 480, 25 fps, 275프레임이며 OpenCV로 열어 확인했다. 렌더링은 오프스크린으로 수행했다. 자동 테스트 10개, 기존 Push 회귀 검사 및 제공 모델·자산 316개 ZIP 해시 대조를 통과했다.

## 전체 Pick-and-place 물리 진단

2026-11-30(KST)에 Windows의 기존 `.venv`에서 실행했다. [교수님 공식 안내](docs/TERM_PROJECT.pdf)의 성공 기준과 [7조 계획서](<docs/7조_텀프로젝트_계획서 (1).pdf>)를 사용했다. 진단은 기존 파지·리프트를 재사용하고, 정해진 위치·손목 목표를 관절 공간에서 보간하여 position actuator에 전달한다. 실제 접촉과 자유 큐브 물리는 그대로 사용한다. Seed 시험은 `reset(seed=…)`의 원래 큐브 위치와 yaw를 유지하며, 파지 방향 후보만 정사각형의 π/2 대칭에서 선택한다.

### 목표 IK, 경로, 해제

- `(0.390, 0.000) m`에서 Z `0.009, 0.025, 0.055, 0.080 m`와 손목 flex 목표 5개를 점 위치 IK로 검사했다. flex `1.23 rad`, roll `0.047 rad`의 네 높이 IK 잔차는 모두 0.010 mm 이하였다. 해당 해에서 TCP 접근축은 수직 아래 방향에서 약 30.2°–36.8° 기울었다. flex `1.658 rad`에서는 같은 조건의 선택된 IK 수치해가 약 90.6–116.7 mm의 잔차로 거부됐다. 이는 현재 시드·손목 목표·해법의 결과다.
- 빈 손은 실제 actuator로 운반 waypoint를 지나 목표 중심 상공 Z `0.055 m`까지 이동했다. 이어 `X=0.373 m`의 하강·개방·후퇴를 수행했다. 물리 16.14초 동안 로봇과 작업판, 로봇 자체 및 큐브 간섭이 검출되지 않았다. 정착한 waypoint EEF 오차는 최대 약 0.35 mm, 다섯 팔 관절의 최소 한계 여유는 약 0.0399 rad였다.
- 중앙 운반 waypoint는 `(0.321,0,0.058) → (0.350,0,0.056) → (0.373,0,0.055) m`, flex `1.57 → 1.48 → 1.33 rad`, roll `0.047 rad`였다. 리프트 후 그리퍼 명령을 `0.075 → 0.055 rad`로 바꿨다. 중앙 운반 중 TCP 기준 큐브 위치 최대 변화는 3.03 mm, 최소 팔 관절 여유는 약 0.0401 rad였다.
- 초기 경로에서 TCP X `0.379 m`를 사용하자 개방 뒤 회전한 큐브의 한 꼭짓점이 영역을 벗어났다. TCP X를 `0.373 m`로 조정했다. 최종 중앙 시도는 TCP Z `0.009 m`의 목표를 향해 하강하다가 실제 판 지지를 감지해 TCP Z 약 15.1 mm에서 멈췄다. 하강 종료와 IK 목표의 차이는 판 지지에 따른 의도적인 조기 중단이다.
- 작업용 개방은 `0.25 rad`, 해제 목표는 `0.55 rad`로 분리했다. 해제는 실제 관절각 `≥0.54 rad`, 바닥 지지, 로봇이 큐브에 힘을 가하는 접촉 없음으로 확인했다. 중앙에서 개방 시작부터 최초 접촉 소실까지 큐브가 3.04 mm 이동했고 안정화까지 총 8.15 mm 이동했다. 개방 과도 구간의 위치 변화가 남아 있다. 후퇴 이후 재접촉은 없었고 큐브의 XY 변화는 수치 오차 수준이었다. 최종 중심은 `(0.393214, 0.004369) m`, 가장 가까운 목표 경계까지의 밑면 꼭짓점 여유는 7.98 mm였다.

### 성공 판정과 배치별 결과

`success.py`의 판정기는 물리 2 ms마다 초기 비접촉, 양 턱의 실제 파지, 판 위 10 mm 이상의 리프트, 파지한 채 목표에 도달한 이력, 지지면에 놓인 이력을 확인한다. 회전행렬을 적용한 로컬 -Z 면 네 꼭짓점을 검사하고, 세워진 상태에서 판 지지·개방 도달·로봇 접촉 해제가 동시에 성립하면 2초 연속 시간을 잰다. 위반하면 연속 시간이 초기화된다. 30초 경계의 완료는 성공이고 미완료는 시간 초과다. 접촉 검출은 jaw 및 floor 법선력 0.02 N을 기준으로 하며, 완전 해제에서는 로봇-큐브 활성 양의 접촉력도 확인한다. 10 mm와 직립 허용 10°는 이 진단에서 사용한 수치 기준이다.

| 배치 | 판정 | 물리 종료 시간 (s) |
| --- | --- | ---: |
| 중앙 0° | 성공 | 19.382 |
| +15° | 운반 중 양쪽 턱 접촉 기준 이탈 | 13.830 |
| −15° | 운반 중 양쪽 턱 접촉 기준 이탈 | 15.034 |
| +30° | 운반 중 양쪽 턱 접촉 기준 이탈 | 14.344 |
| Seed 0 | 성공 | 19.262 |
| Seed 1 | 성공 | 19.362 |
| Seed 2 | 운반 중 양쪽 턱 접촉 기준 이탈 | 15.066 |
| Seed 3 | 운반 중 양쪽 턱 접촉 기준 이탈 | 14.072 |
| Seed 4 | 운반 중 양쪽 턱 접촉 기준 이탈 | 14.214 |
| Seed 5 | 운반 중 양쪽 턱 접촉 기준 이탈 | 14.284 |
| Seed 6 | 성공 | 19.232 |
| Seed 7 | 성공 | 19.372 |
| Seed 8 | 성공 | 19.302 |
| Seed 9 | 운반 중 양쪽 턱 접촉 기준 이탈 | 15.196 |

고정 표본은 1/4, Seed 0~9는 5/10의 **진단 스크립트 결과**다. 실패 시점의 큐브 최저점은 작업판 위 약 31 mm였고 TCP 상대 이동은 약 10.3–11.3 mm였다. 접촉 저하 시 중단했으므로 이후 낙하 여부는 확인하지 않았다. 가까운 TCP 경로와 다른 운반 닫힘각 후보도 짧게 비교했으나 대각 배치의 불안정은 해소되지 않았다. 다음 분석 항목은 운반 중 손목 기울기·roll 변화, 접촉면 깊이, 하강에 들어가기 전 미끄러짐 검출이다.

### 실행과 검증 파일

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location .\source_code
& $python -B -u -m pick_place_sac.diagnose_place --seeds --video
& $python -B -m unittest discover -s tests -v
& $python -B -X faulthandler -u .\run_on_cpu.py --mode inspect
```

[요약 CSV](source_code/outputs/pick_place/full_diagnostics/summary.csv), [목표 IK CSV](source_code/outputs/pick_place/full_diagnostics/goal-ik.csv), [빈 손 경로 CSV](source_code/outputs/pick_place/full_diagnostics/empty-path.csv), [중앙 배치 트레이스](source_code/outputs/pick_place/full_diagnostics/central-placement.csv), [중앙 전체 MP4](source_code/outputs/pick_place/full_diagnostics/central.mp4)를 저장했다. 같은 폴더에 각 배치 트레이스와 단계별 Top·Front PNG가 있다. 중앙 영상은 1280 × 480, 25 fps, 485프레임으로 디코딩을 확인했다. 자동 테스트 21개와 기존 Push 회귀가 통과했고, 제공 모델·자산 316개는 원본 ZIP과 일치했다. 실물 점검은 [REAL_ROBOT_CHECKLIST.md](REAL_ROBOT_CHECKLIST.md)에 정리했다.
