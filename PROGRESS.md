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
| A (RL·MuJoCo·SAC) | **12/9 저녁 최종 후보 교체:** [`source_code/policies/sensor36_wide_sac`](source_code/policies/sensor36_wide_sac). 중앙 3/3, 개발 90회 42/90 성공(47%, 세 배치). 직전 `sensor36_dagger_sac`는 같은 90회에서 14/90. 입출력 계약·제어 설정·`calibration.json`은 이전과 같다(폴더만 바꾸면 된다) | 새 정책으로 실물 연동, 시뮬레이션 성공률 개선 계속 |
| B (Vision) | B가 작성 | 12/8 YOLO 개선·실물 검출 확인 |
| C (실물 제어) | C가 작성 | 12/8 실물 연동·안전 점검 |

## A: RL·MuJoCo·SAC

- **12/9 저녁 최종 후보: [`sensor36_wide_sac`](source_code/policies/sensor36_wide_sac)** (SHA-256 `3edbe892…`). 같은 시연·DAgger 데이터로 actor만 넓혀(128×2 → 256×3) BC 32,000 → BC 정규화 SAC 30,000전이(기본 + 리프트 보상, BC 항 가중치 1000). 정책이 팔·손목·그리퍼 6축을 직접 출력한다. 입력(33개 센서값, 내부 36개 특징)과 제어 설정은 그대로다.
  - **시뮬레이션** (공식 Seed 아님, 정렬/파지/들기/운반/안착/해제/성공): 중앙 3 **3/3/3/3/3/3/3** (세 배치 모두), 개발 36000–36029 30/29/29/26/18/16/**14**, 36030–36059 30/29/29/29/20/19/**15**, 36060–36089 30/29/29/27/23/22/**13**. 합계 **42/90**, 직전 후보 14/90.
  - 묶음에서 중앙 3 재실행 3/3 성공(13.2–13.3초). 어댑터 점검(`policy_adapter check`, 3 seeds): 재설정·로더·관측 재생 차이 0, 추론 p95 약 1 ms.
  - **행동 잡음 0.02 (개발 36000–36029):** 중앙 3/3/3/3/3/3/**1**, 개발 30/27/27/26/13/12/**7**. 직전 후보는 같은 조건에서 중앙 1/3, 개발 9/30이었다. 결정론 평가는 3배 좋지만 행동 잡음에는 더 약할 수 있다(실물 구동 오차에 민감할 가능성).
  - 남은 실패는 놓기 전후(안착·해제·2초 유지)에 몰려 있다. SAC는 이번에도 성능을 올리지 않고 유지했다(BC 45/90 → SAC 42/90).
  - **재현:** `source_code`에서 `python -m pick_place_sac.sensor36 --policy policies/sensor36_wide_sac/policy.zip --control policies/sensor36_wide_sac/policy_control.yaml --calibration policies/sensor36_wide_sac/calibration.json --seeds 36000-36029`
- **직전 후보 (12/9 낮, 보존): [`sensor36_dagger_sac`](source_code/policies/sensor36_dagger_sac)** (SHA-256 `ec82adc3…`). 상태 기반 참조 제어기(시연 생성 전용)의 시연으로 BC → DAgger 1회 → BC 정규화 SAC 30,000전이(기본 + 리프트 보상, BC 항 가중치 1000). 정책이 팔·손목·그리퍼 6축을 직접 출력한다. 입력은 이전과 같은 33개 센서값(내부 36개 특징), 제어 설정 파일도 같다.
  - **시뮬레이션** (공식 Seed 아님, 정렬/파지/들기/운반/안착/해제/성공): 중앙 3 **3/3/3/3/3/3/3**, 개발 36000–36029 30/29/29/16/12/12/**4**, 개발 36030–36059 30/25/23/17/9/9/**5**, 행동 잡음 0.02 개발 30 **9/30**. 이전 후보는 같은 조건에서 중앙 1/3, 3/30·2/30, 잡음 1/30.
  - 잡기·들기는 크게 좋아졌다(개발 30 들기 6 → 29). 남은 실패는 대부분 놓을 때 목표 칸을 몇 mm 벗어나는 경우다.
  - SAC는 BC 항을 약하게 걸면(가중치 10) 갱신 직후 무너졌다. 가중치 1000에서는 성능을 유지했지만 크게 올리지는 못했다. 상세: [A 진행 기록](docs/progress/A_PROGRESS_LOG.md)
  - **재현:** `source_code`에서 `python -m pick_place_sac.sensor36 --policy policies/sensor36_dagger_sac/policy.zip --control policies/sensor36_dagger_sac/policy_control.yaml --calibration policies/sensor36_dagger_sac/calibration.json --seeds 36000-36029`
- **이전 후보 (12/5, 보존).** 시연 행동 복제(BC)로 초기화한 뒤 BC 정규화 SAC로 10,000전이 학습했다(기본 + 리프트 보상). 정책이 팔·손목·그리퍼 6축을 직접 출력한다. 입력은 실물 어댑터의 33개 센서값이다(내부에서 36개 특징으로 계산).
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
