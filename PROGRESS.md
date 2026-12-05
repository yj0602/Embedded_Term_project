# 7조 진행 상황

갱신일: 2026-12-05. 각 역할은 자기 절만 갱신한다. 상세 기록은 역할별 문서에 둔다.

## 일정

| 날짜 | 내용 |
| --- | --- |
| 12/6–7 | A: 보고서용 비교실험·분석 정리 |
| **12/8 (화)** | **실물 연동: A 최종 후보 정책 + B 인식 + C 로봇.** [12/8 체크리스트](docs/CHECKLIST_1208.md) |
| 12/9–19 | 실물 결과로 조건 조정, 정책 확정, 공식 Seed 0–9 시뮬레이션 영상, 보고서 |
| 12/21 (월) | 검사: 실물 4회, 제출물 확인, 개인 질의응답 |

## 현재 상태

| 역할 | 상태 | 다음 작업 |
| --- | --- | --- |
| A (RL·MuJoCo·SAC) | 최종 후보 정책 [`source_code/policies/sensor36_final`](source_code/policies/sensor36_final) 확정. 시뮬레이션 개발 30회 3/30 성공. 실물 어댑터 연결은 시뮬레이션 로그로 확인함(로봇 미연결) | 12/8 실물 연동 지원, 실측 속도로 시뮬레이션 조건 재확인 |
| B (Vision) | B가 작성 | 12/8 YOLO 개선·실물 검출 확인 |
| C (실물 제어) | C가 작성 | 12/8 실물 연동·안전 점검 |

## A: RL·MuJoCo·SAC

- **최종 후보.** 시연 행동 복제(BC)로 초기화한 뒤 BC 정규화 SAC로 10,000전이 학습했다(기본 + 리프트 보상). 정책이 팔·손목·그리퍼 6축을 직접 출력한다. 입력은 실물 어댑터의 33개 센서값이다(내부에서 36개 특징으로 계산).
- **시뮬레이션 성능** (개발 30회, 공식 Seed 아님): 정렬 24 / 파지 17 / 리프트 6 / 운반 5 / 안착 3 / 해제 3 / **성공 3**. 성공 시간 13.8–15.4초. 주 병목은 파지 후 리프트다.
- **실물 연결 준비.** 기존 `PolicyAdapter`가 최종 후보를 읽는다(외부 계약 `pick-place-obs33-action6-v1` 유지). 시뮬레이션이 만든 C 형식 로그로 모의 실행했다: 어댑터·로더·C 관측 재생의 행동 차이 0, 추론 1 ms 미만. 실제 로봇 기록으로는 아직 확인하지 않았다. [연동 문서](POLICY_INTEGRATION.md)
- **보고서 자료.** [A 결과 정리](docs/A_RL_RESULTS.md) (설계, 비교실험 3개, 실패 원인과 한계) · [전체 평가 수치](docs/A_comparison.csv) · [상세 진행 기록](docs/progress/A_PROGRESS_LOG.md)
- **재현:** `source_code`에서
  `python -m pick_place_sac.sensor36 --policy policies/sensor36_final/policy.zip --control policies/sensor36_final/policy_control.yaml --calibration policies/sensor36_final/calibration.json --seeds 36000-36029`
- **열린 문제.** 실물 관절 속도(시뮬레이션은 드라이버 설정값을 잠정 적용), 실물에서 C 안전 차단 빈도, 공식 Seed 평가(정책 확정 후 1회).

## B: Vision

B가 작성한다.

## C: 실물 제어

C가 작성한다.
