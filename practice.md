# [12주차] 무작위 배치와 조별 보상 설계 — 실습 안내서

[강의 자료](lecture.md)

## 0. 실습 목표

두 큐브의 배치가 달라져도 접촉을 만드는 정책을 학습한다. 조별로 어떤 행동을 유도할지 정하고 보상을 구현한 후, 새 SAC 정책을 한 번 학습하고 평가한다.

**환경 확인 → 보상·SAC TODO → 5,200 Step 확인 학습 → 120,000 Step 본 학습 → 100 Episode 평가·Viewer → 결과 설명**

## 1. 실습 폴더와 가상환경 준비

### 1.1 가상환경 준비

WSL Ubuntu 터미널에서 아래 두 방법 중 하나를 선택한다. 11주차와 12주차의 `requirements.txt`는 같다.

**기존 환경 사용** — 11주차 또는 12주차 실습에서 패키지 설치까지 마친 가상환경이 있으면 그대로 사용한다. 이미 `~/week12/.venv`가 있는 경우는 다음과 같다.

```bash
mkdir -p ~/week12/sac_lab
source ~/week12/.venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
```

11주차 환경을 쓰려면 `source` 경로를 `~/week11/.venv/bin/activate`로 바꾼다. 환경을 켠 뒤 1.2절에서 12주차 제공 파일을 배치한다.

**새 환경 만들기** — 가상환경이 없을 때 사용한다. 아래 명령은 기존 학습 결과를 보존한다.

```bash
mkdir -p ~/week12/sac_lab
cd ~/week12
python3 -m venv .venv
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
```

`ensurepip is not available`이 나오면 `sudo apt install python3-venv`로 설치한 뒤 `python3 -m venv .venv`부터 다시 실행한다.

### 1.2 제공 파일 배치

`source_code` 안의 내용이 `~/week12/sac_lab/`에 아래와 같이 놓이도록 한다. 문서는 따로 열어 두면 된다.

```text
~/week12/
├── .venv/                           # 12주차에 가상환경을 둔 경우
└── sac_lab/
    ├── config.yaml
    ├── requirements.txt
    ├── run_on_cpu.py                  # Windows CPU 고정 실행기
    ├── models/
    │   ├── push_scene.xml
    │   ├── physicai_arm.xml
    │   ├── robot.xml
    │   └── assets/
    └── week12_sac/
        ├── env.py
        ├── observation.py
        ├── reward.py                 # TODO 1
        ├── train.py                  # TODO 2~4
        ├── evaluate.py               # TODO 5~6
        ├── inspect_environment.py
        ├── visualize.py
        └── visualization.py
```

### 1.3 패키지 설치

이전 실습에서 설치를 마친 가상환경을 활성화했다면 아래 명령을 실행하고 2절로 진행한다. `pip check`는 설치된 패키지의 의존성 충돌을 확인한다. 2절에서 패키지를 찾지 못하면 현재 가상환경을 확인한 뒤 아래 설치 명령을 실행한다.

```bash
cd ~/week12/sac_lab
python3 -m pip check
```

새 가상환경을 만들었다면 다음 명령으로 패키지를 설치한다. 이 실습은 CPU용 PyTorch를 사용한다.

```bash
cd ~/week12/sac_lab
python3 -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install --no-cache-dir -r requirements.txt
python3 -m pip check
```

## 2. 초기 배치 확인

```bash
python3 -m week12_sac.inspect_environment --reset-only
python3 -m week12_sac.visualize
```

첫 명령에서 관측 형태는 `(38,)`, 행동 형태는 `(3,)`으로 나온다. `straight`, `diagonal_left`, `diagonal_right`별로 초록·파랑 큐브의 위치를 확인한다.

두 번째 명령은 자유 시점, Top, Front 세 창을 연다. `R`을 눌러 다른 배치에서 시작하는지 확인한다. `Q` 또는 `Esc`로 종료한다.

## 3. TODO 여섯 곳 작성

해당 위치의 `raise NotImplementedError(...)`를 작성한 코드로 교체한다. 사용할 API와 입력값은 [강의 자료](lecture.md)와 소스 주석을 참고한다.

| TODO | 파일 | 할 일 |
|---|---|---|
| 1 | `reward.py` | 유도할 행동을 정하고 행동 전후 상태로 보상을 설계한다. 총 보상과 항목별 점수를 반환한다. |
| 2 | `train.py` | 제공 학습 설정으로 SAC 모델을 생성한다. |
| 3 | `train.py` | 지정한 Step과 제공 콜백으로 학습한다. |
| 4 | `train.py` | 학습 완료 정책을 최종 정책 경로에 저장한다. |
| 5 | `evaluate.py` | 지정한 정책을 CPU에 불러온다. |
| 6 | `evaluate.py` | 현재 관측으로 평가 행동을 예측한다. |

`reward.py`에 사용할 보상 항목과 계수를 정한다. 조별로 **유도하려는 행동을 한 문장으로 적고**, 그 행동이 일어난 한 Step을 골라 항목별 점수와 총 보상을 설명한다. 성공·실패 여부는 환경에서 전달된다. 그때 줄 점수는 조별로 정한다.

## 4. 코드와 보상 확인

```bash
python3 - <<'PY'
from pathlib import Path
import ast

for path in Path("week12_sac").glob("*.py"):
    code = path.read_text(encoding="utf-8")
    ast.parse(code)
    assert "raise NotImplementedError" not in code, f"남은 TODO: {path}"
print("Source check OK")
PY
python3 -m week12_sac.inspect_environment
```

`Gymnasium API and reward sum OK`가 출력되는지 확인한다. 이 명령에 표시되는 보상 항목과 값은 조별 구현에 따라 달라진다. 종료 제한과 성공·실패 기준은 [강의 자료](lecture.md)에 나와 있다.

## 5. 정책 학습

### 5.1 짧은 확인 학습

`outputs/smoke`에는 확인 학습 결과만 저장한다. 같은 이름의 폴더가 있으면 새 이름을 쓰고 아래의 `--run-name`, `--run`, 검사 경로에 모두 같은 이름을 넣는다.

```bash
python3 -X faulthandler -u -m week12_sac.train --run-name smoke --steps 5200 --device cpu --threads 1
python3 - <<'PY'
import json
from pathlib import Path

run = Path("outputs/smoke")
metrics = json.loads((run / "metrics.json").read_text())
assert metrics["steps_completed"] == 5200
assert metrics["gradient_updates"] == 200
assert (run / "policy_final.zip").is_file()
print("Smoke OK: 5,200 Step, 200 updates, policy saved")
PY
python3 -m week12_sac.evaluate --run smoke --episodes-per-scenario 2
```

처음 5,000 Step은 전이를 모으는 구간이다. 이 실험에서는 200회 갱신과 정책 저장·불러오기를 확인한다.

### 5.2 조별 본 학습

```bash
python3 -X faulthandler -u -m week12_sac.train --run-name baseline --steps 120000 --device cpu --threads 1
```

`baseline`은 실행 이름이다. 같은 이름으로 실행하면 기존 결과를 보존하고 종료한다. 재시도할 때에는 `--run-name`에 `baseline_retry01`처럼 새 이름을 넣고, 평가와 Viewer의 `--run`에도 같은 이름을 지정한다. **본 학습은 120,000 Step으로 고정한다.** 채점에는 이 Step 수를 완료한 실행만 사용한다. 학습 시간은 PC와 조별 보상에 따라 달라지며 터미널에 `Progress`와 남은 시간 추정값이 표시된다. `outputs/baseline/metrics.json`에 실제 학습 시간이 기록된다.

교수자 예시 보상과 수정 전 그리퍼 모델로 i5-13400F CPU에서 실행했을 때 120,000 Step에 약 25분이 걸렸다. 이 시간은 학습 중 검증을 포함한다.

| 결과 파일 | 내용 |
|---|---|
| `policy_final.zip` | 본 학습을 마친 정책 |
| `policy_best.zip` | 별도 검증으로 선택된 정책 |
| `metrics.json` | 완료 Step 수, 갱신 횟수, 학습 시간 |
| `run_config.yaml`, `reward_used.py` | 해당 실행의 설정과 시작할 때 사용한 보상 코드 |
| `evaluations/history.csv` | 학습 중 검증 성공률 |

## 6. 최종 평가와 Viewer

```bash
python3 -m week12_sac.evaluate --run baseline
python3 -m week12_sac.visualize --run baseline
```

### 6.1 채점 기준

모든 조는 120,000 Step을 완료한 실행의 `policy_final.zip`을 사용한다. 추가 학습으로 얻은 정책은 채점에 사용하지 않는다. 안내된 기본 평가 명령을 실행하면 모든 조에 같은 Seed가 적용되며, **직선 34회, 왼쪽 대각선 33회, 오른쪽 대각선 33회로 총 100회** 평가한다.

**두 큐브가 접촉한 에피소드마다 1점을 부여한다.** 87회 성공하면 87점이다. 시간 초과나 접촉 없이 끝난 에피소드는 0점이다. 5,200 Step 확인 학습이나 학습 중 검증 결과는 채점에 사용하지 않는다.

`outputs/baseline/evaluation_final/`의 `evaluation_summary.json`과 `evaluation_episodes.csv`를 확인한다. 같은 실행을 다시 평가하면 기본 폴더의 결과가 갱신된다. 별도 결과를 남길 때는 평가 명령 끝에 `--output-dir outputs/baseline/evaluation_repeat01`을 붙인다. 표에 나오는 거리는 두 큐브의 중심 간 XY 거리이며, 실제 접촉에 성공해도 이 거리는 남는다.

Viewer에서는 초록 큐브에 접근하고 파랑 큐브 쪽으로 미는지 살펴본다. `R`은 새 배치, `Space`는 일시정지, `Q` 또는 `Esc`는 종료다. 특정 배치만 보고 싶으면 `--scenario diagonal_right`처럼 옵션을 붙인다.

## 7. 결과 설명과 정리

조교에게 보상 설계 의도와 계산한 한 Step 예시, 평가 결과, Viewer에서 관찰한 행동을 설명한다. 예시가 필요하면 [강의 자료의 보상 설계와 평가 결과 읽기](lecture.md#5-원하는-행동부터-정하기)를 참고한다.

| 기록할 항목 | 확인 내용 |
|---|---|
| 설계 | 장려할 행동, 보상 항목·계수, 한 Step의 계산 예시 |
| 학습 | 실행 이름, Seed, 완료 Step, 실제 시간 |
| 평가 | 직선·좌우 대각선 각각의 성공 횟수, 성공 시 평균 Step, 이탈 및 시간 초과 |
| 관찰 | 잘 되는 배치, 실패한 배치와 눈에 띈 움직임 |

제출을 마친 뒤 조별 코드·정책·평가 결과를 백업한다. 가상환경 사용을 마치면 `deactivate`를 실행한다.

텀프로젝트에서 관측이나 보상 입력을 확장하는 방법은 [강의 자료 8절](lecture.md#8-텀프로젝트에서-관측과-보상-확장)을 참고한다.

## 8. 문제가 생기면

| 증상 | 확인 |
|---|---|
| `No module named week12_sac` | 활성화한 venv와 현재 폴더 `~/week12/sac_lab`을 확인한다. |
| `NotImplementedError` | 로그의 TODO 번호에 해당하는 함수를 완성한다. |
| 실행 폴더가 이미 있음 | 기존 폴더를 보존하고 새 실행 이름을 사용한다. 평가와 Viewer에도 같은 이름을 넣는다. |
| `Segmentation fault` 또는 `Windows fatal exception` | 마지막 Progress를 확인하고 8.1절의 실행기로 새 이름으로 시작한다. |
| Viewer가 열리지 않음 | WSL에서는 WSLg가 연결됐는지 확인한다. Windows에서는 데스크톱 세션에서 실행한다. API 검사·학습·평가는 터미널에서 진행한다. |

### 8.1 Windows CPU를 고정해 다시 실행

학습 중 `Segmentation fault`나 `Windows fatal exception`으로 종료되면 기존 `outputs`를 보존한다. 이 절에서는 **Windows PowerShell**을 열고, Windows의 논리 CPU를 지정한 상태에서 새 이름으로 학습을 시작한다. WSL2에서 지정하는 CPU 번호는 가상 CPU 번호이므로 이 절의 Windows CPU 번호와 구분한다.

#### 1. Windows 실습 폴더를 준비한다

학생용 ZIP을 풀고 `source_code` **폴더 안의 내용**을 `C:\lab\week12\sac_lab` 같은 영문 경로에 복사한다. `sac_lab`을 열었을 때 `run_on_cpu.py`와 `config.yaml`이 바로 보여야 한다. WSL에서 TODO를 이미 작성했다면, 작성한 `reward.py`, `train.py`, `evaluate.py`도 Windows 쪽의 `week12_sac`에 옮긴다.

```text
C:\lab\week12\
├── .venv\                         # Windows 가상환경을 여기에 만드는 경우
│   └── Scripts\
│       └── python.exe
└── sac_lab\                       # PowerShell 명령을 실행하는 위치
    ├── run_on_cpu.py
    ├── config.yaml
    ├── requirements.txt
    ├── models\                     # XML과 assets 폴더를 함께 복사한다
    ├── week12_sac\                 # reward.py, train.py, evaluate.py 등
    └── outputs\                    # 실행한 뒤 생성된다
        ├── baseline\               # 이전 실행이 있다면 보존한다
        ├── baseline_retry01_smoke\ # 확인 학습 결과
        └── baseline_retry01\       # 본 학습·평가 결과
```

#### 2. 작업 위치와 Windows Python을 확인한다

아래 경로는 예시다. 다른 곳에 파일을 복사했다면 `$project`를 바꾸고, 기존 Windows 가상환경을 사용한다면 `$python`만 그 환경의 `Scripts\python.exe` 경로로 바꾼다. 가상환경 활성화 명령 없이 이 Python을 직접 실행한다.

```powershell
$project = "C:\lab\week12\sac_lab"
$python = "C:\lab\week12\.venv\Scripts\python.exe"
Set-Location -LiteralPath $project
Test-Path -LiteralPath .\run_on_cpu.py
Test-Path -LiteralPath .\config.yaml
Test-Path -LiteralPath $python
```

앞의 두 경로가 `False`이면 PowerShell의 현재 위치와 ZIP에서 복사한 폴더를 확인한다. 마지막 경로가 `False`이고 Windows용 가상환경이 없다면 Windows Python 3.11이 설치된 상태에서 아래 명령으로 만든다. Python 3.12를 설치했다면 `-3.11`을 `-3.12`로 바꾼다. 이 예시는 위 폴더 구조를 기준으로 한다.

```powershell
py -3.11 -m venv "C:\lab\week12\.venv"
& $python -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install --no-cache-dir -r requirements.txt
```

#### 3. CPU와 새 실행 이름을 정하고 환경을 확인한다

이 PC에서는 먼저 `$cpu = 23`을 사용한다. `$run`은 `outputs`에 아직 없는 이름으로 정한다. 첫 번째 명령 블록에서 변수를 설정하고 `pip check`의 결과가 `No broken requirements found.`인지 확인한다. 같은 코드로 이 절의 환경과 보상 검사를 이미 통과했다면 첫 번째 블록을 실행한 뒤 4단계로 이동한다.

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
& $python -m pip check
$cpu = 23
$run = "baseline_retry01"
```

처음 실행하는 경우 초기 배치 검사에서 `Windows logical CPU: 23`과 세 배치가 표시되는지 확인한다.

```powershell
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --mode inspect --reset-only
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --mode visualize
```

초기 Viewer를 확인한 뒤 `Q` 또는 `Esc`로 닫는다. TODO 여섯 곳을 채운 뒤 PowerShell에서 소스와 보상을 검사한다.

```powershell
@'
from pathlib import Path
import ast

for path in Path("week12_sac").glob("*.py"):
    code = path.read_text(encoding="utf-8")
    ast.parse(code)
    assert "raise NotImplementedError" not in code, f"남은 TODO: {path}"
print("Source check OK")
'@ | & $python -
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --mode inspect
```

#### 4. 확인 학습을 거쳐 본 학습을 다시 시작한다

확인 학습이 끝나면 `outputs\baseline_retry01_smoke\metrics.json`에서 `steps_completed`가 5200, `gradient_updates`가 200인지 확인한다. `$run`을 바꿨다면 확인 학습 폴더 이름에도 그 값이 들어간다.

```powershell
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --run-name "${run}_smoke" --steps 5200 --device cpu --threads 1
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --mode evaluate --run "${run}_smoke" --episodes-per-scenario 2
```

확인 학습과 평가가 정상 종료되면 새 이름으로 본 학습을 0 Step부터 시작한다.

```powershell
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --run-name $run --steps 120000 --device cpu --threads 1
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --mode evaluate --run $run
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --mode visualize --run $run
```

본 학습이 끝난 뒤 `outputs\baseline_retry01\policy_final.zip`을 확인하고 평가와 Viewer 명령을 순서대로 실행한다. 학습의 `--run-name`과 평가·Viewer의 `--run`에는 같은 이름을 사용한다. 평가 결과는 해당 실행 폴더의 `evaluation_final`에 저장된다.

다른 PC에서 23을 사용할 수 없으면 실행기에 표시된 허용 번호 중에서 번호를 고른다. 같은 문제가 반복되면 `$cpu`를 다른 번호로, `$run`을 `baseline_retry02`처럼 새 이름으로 바꾼 뒤 확인 학습부터 다시 한다. `--cpu-core`를 생략하면 실행 가능한 가장 큰 번호를 선택한다. 이는 실행기의 기본 선택이다. CPU 고정은 해당 Python 프로세스에 적용되므로 Windows 자체는 다른 CPU를 계속 사용한다.
