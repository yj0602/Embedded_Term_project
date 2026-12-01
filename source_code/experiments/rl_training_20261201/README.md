# A 담당 학습·검증 산출물

아카이브는 **MuJoCo 재현과 Dry-run 전용**이다. C의 실측 제어 주기·지연·TCP 보정 및 실물 안전 검증 전에는 장치에 명령을 보내지 않는다.

- `basic/`, `shaped/`에는 선택된 정책과 마지막 정책, 정책에 대응하는 제어·학습 설정, 모델 해시, 완료 에피소드와 평가 로그를 둔다.
- `comparison.json`은 두 보상의 학습 속도, 성공 및 단계 달성률과 공통 보상으로 다시 계산한 결과를 담는다.
- `cadence.csv`, `cadence_learning_rates.csv`는 10·20·40·50 ms에서 물리 진단과 SAC 처리량을 담는다.
- `transport.csv`, `transport_carry.csv`는 다섯 실패 배치의 한 변수씩 변경한 결과와 양쪽 턱 힘·TCP 상대 이동을 담는다.

리플레이 버퍼, 중간 체크포인트, 전체 TensorBoard와 모든 단계의 진단 CSV는 로컬 실행 폴더에서 보존한다. 동봉 ZIP에서 로컬 TensorBoard 경로를 비웠으며 실행 폴더의 원본 ZIP과 동일한 입력의 Action을 비교한다. [방법·명령·결과](../../../RL_TRAINING.md)
