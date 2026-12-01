# Dry-run 확인용 SAC 정책

**실물 구동에 사용하지 않는다.** 중앙 고정 배치에서 개선 보상으로 CPU 512스텝·384회 갱신한 확인용 정책이다. 결정론적 중앙 배치 평가에서 파지와 리프트를 달성하지 못했고 물리 시간 30초에 종료했다. `policy_final.zip`의 SHA-256은 `23834c2eed1a6150cc253b32d930edb14e9b43dd682e0c41d1db50efb24205be`다.

- `observation_example.json`은 33개 값의 정규화 관측이다.
- `synthetic_feedback.json`은 준비 자세의 합성 관절·카메라 기록이다.
- `run.json`, `policy_control.yaml`, `sac_config.yaml`에는 실행 설정, 관측 정규화용 한계 및 훈련 파라미터가 있다.

[Dry-run 명령과 실물 팀 인계](../../../SAC_ROBOT_DRY_RUN.md)
