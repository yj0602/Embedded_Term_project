# 임베디드시스템설계및실험 텀프로젝트

단일 큐브 Pick-and-place의 MuJoCo·SAC 환경과 7조 카메라 인식 모듈을 포함한다. [B 담당 인식 모듈 문서](source_code/perception/README_PERCEPTION.md) · [팀 인터페이스](INTERFACE.md)

**현재 상태와 12/8 실물 연동:** 최종 후보 정책 [`source_code/policies/sensor36_v11g_sac`](source_code/policies/sensor36_v11g_sac) (12/10 교체, 이전 `sensor36_widedag_sac`·`sensor36_wide_sac`·`sensor36_dagger_sac`·`sensor36_final`) · [정책 연동 문서](POLICY_INTEGRATION.md) · [12/8 체크리스트](docs/CHECKLIST_1208.md) · [진행 상황](PROGRESS.md) · [작업 지침](AGENTS.md)

## 실습실 Windows 환경과 Dry-run

Python 3.12가 설치된 컴퓨터에서 저장소 루트를 열고 PowerShell로 실행한다.

```powershell
py -3.12 -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install -r .\source_code\requirements.txt
Set-Location .\source_code
$smoke = ".\examples\smoke_shaped"
& $python -B -m pick_place_sac.dry_run --run-dir $smoke --feedback "$smoke\synthetic_feedback.json"
```

**동봉 정책은 실습실 Dry-run 전용이다.** CPU 512스텝 확인 학습에서 저장과 추론을 검증했고, 중앙 배치 평가는 0/1 성공이었다. Dry-run에는 장치 명령 발행 경로가 없다. 출력의 `hardware_output`은 `false`, `physics_time_s`는 `0.0`이며 6개 Action과 모델 IK의 관절 후보값을 확인할 수 있다. `--feedback`을 생략하면 시뮬레이션 초기 관측을 사용한다. [동봉 파일 안내](source_code/examples/smoke_shaped/README.md) · [33D Observation·6D Action 및 입력 JSON 규격](SAC_ROBOT_DRY_RUN.md)

같은 환경에서 B의 인식 테스트와 시뮬레이션 검사를 실행할 수 있다. 인식용 ROS 2 설정, 카메라 보정, 선택 YOLO는 B 담당 문서를 따른다.

```powershell
& $python -B -m unittest discover -s tests -v
& $python -B -m perception.sim_evaluate --backend hsv --seeds 0 1 2 3 4 5 6 7 8 9 --out outputs/perception_hsv_lab
& $python -B .\run_on_cpu.py --mode inspect
```
