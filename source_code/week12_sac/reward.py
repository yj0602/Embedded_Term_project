"""Design the reward from the positions before and after one action."""

import numpy as np


def week12_reward(step: dict) -> tuple[float, dict[str, float]]:
    """Return the total reward and the scores that make up that total.

    before / after contain eef_xyz (gripperframe), tip_xyz (moving_fingertip),
    green_xyz and blue_xyz (cube centers). All are XYZ arrays in base_link,
    in meters. Action is the normalized XYZ request, not displacement.
    success and failure are booleans determined by the environment.
    """
    # TODO 1 — step의 before·after 좌표로 유도하고 싶은 행동에 점수를 준다.
    # 성공·실패 점수와 항목 이름을 정하고, 합계와 항목 사전을 반환한다.
    before = step["before"]
    after = step["after"]

    # 행동 전 좌표
    tip_before = np.asarray(before["tip_xyz"])
    green_before = np.asarray(before["green_xyz"])
    blue_before = np.asarray(before["blue_xyz"])

    # 행동 후 좌표
    tip_after = np.asarray(after["tip_xyz"])
    green_after = np.asarray(after["green_xyz"])
    blue_after = np.asarray(after["blue_xyz"])

    # 1. 그리퍼 끝과 초록 큐브 사이의 거리 감소
    approach_before = np.linalg.norm(tip_before - green_before)
    approach_after = np.linalg.norm(tip_after - green_after)

    approach_reward = 5.0 * (approach_before - approach_after)

    # 2. 초록 큐브와 파란 큐브 사이의 거리 감소
    distance_before = np.linalg.norm(
        green_before[:2] - blue_before[:2]
    )
    distance_after = np.linalg.norm(
        green_after[:2] - blue_after[:2]
    )

    progress_reward = 40.0 * (distance_before - distance_after)

    # 3. 파란 큐브 방향으로 초록 큐브 이동
    direction = blue_before[:2] - green_before[:2]
    direction = direction / (np.linalg.norm(direction) + 1e-8)

    movement = green_after[:2] - green_before[:2]

    direction_reward = 10.0 * np.dot(movement, direction)

    # 4. 시간 및 행동 페널티
    time_penalty = -0.01

    action = np.asarray(step["action"])
    action_penalty = -0.002 * np.sum(action ** 2)

    # 5. 성공 및 실패 보상
    success_reward = 30.0 if step["success"] else 0.0
    failure_penalty = -15.0 if step["failure"] else 0.0

    # 항목별 보상
    rewards = {
        "approach": float(approach_reward),
        "progress": float(progress_reward),
        "direction": float(direction_reward),
        "time": float(time_penalty),
        "action": float(action_penalty),
        "success": float(success_reward),
        "failure": float(failure_penalty),
    }

    return float(sum(rewards.values())), rewards