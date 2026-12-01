"""Show Top/Front cameras and a mouse-controlled MuJoCo view."""

from __future__ import annotations

import argparse
import math
import threading
import time

import cv2
import torch
import mujoco.viewer
import numpy as np
from stable_baselines3 import SAC

from .env import PushEnv
from .evaluate import resolve_policy_path
from .observation import OBSERVATION_SIZE
from .visualization import front_view_bgr, top_view_bgr


def _print_reset(environment: PushEnv, seed: int) -> None:
    cube = environment.cube_position(False)[:2]
    direction = environment.cube_position(True)[:2] - cube
    angle = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    print(
        f"reset seed={seed} | scenario={environment._scenario_name} | "
        f"cube=({cube[0]:.3f}, {cube[1]:.3f}) | push angle={angle:+.1f} deg"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None)
    parser.add_argument("--policy", default=None)
    parser.add_argument(
        "--model", choices=("best", "final"), default="final"
    )
    parser.add_argument("--seed", type=int, default=1200)
    parser.add_argument("--scenario", choices=(
        "straight", "diagonal_left", "diagonal_right",
    ), default=None)
    parser.add_argument("--delay", type=float, default=0.04)
    args = parser.parse_args()
    torch.set_num_threads(1)

    environment = PushEnv(render_mode="rgb_array")
    model = None
    if args.run is not None or args.policy is not None:
        policy_path = resolve_policy_path(
            args.run or "latest", args.policy, args.model
        )
        model = SAC.load(str(policy_path), device="cpu")
        if getattr(model, "environment_version", None) != environment.environment_version:
            environment.close()
            raise ValueError(f"Incompatible policy. Train for {environment.environment_version}.")
        print(f"policy={policy_path}")
    else:
        print("Policy 없이 리셋 분포만 확인합니다.")
    print(f"observation={OBSERVATION_SIZE}D, action=XYZ 3D")
    print("R=새 큐브 위치, Space=일시정지, Q/Esc=종료")
    print("MuJoCo 자유 시점과 Top/Front camera 창을 함께 표시합니다.")

    options = {"scenario": args.scenario} if args.scenario else None
    observation, info = environment.reset(seed=args.seed, options=options)
    _print_reset(environment, args.seed)
    paused = False
    pause_requested = threading.Event()
    episode_reward = 0.0
    reset_requested = threading.Event()
    quit_requested = threading.Event()

    def viewer_key(key: int) -> None:
        if key in (ord("r"), ord("R")):
            reset_requested.set()
        elif key == ord(" "):
            pause_requested.set()
        elif key in (ord("q"), ord("Q"), 256):
            quit_requested.set()

    def reset_episode() -> None:
        nonlocal observation, info, episode_reward
        observation, info = environment.reset(seed=None, options=options)
        episode_reward = 0.0
        _print_reset(environment, -1)

    try:
        with mujoco.viewer.launch_passive(
            environment.model, environment.data, key_callback=viewer_key
        ) as viewer:
            with viewer.lock():
                viewer.opt.geomgroup[4] = 1
                viewer.cam.lookat[:] = (0.28, 0.0, 0.22)
                viewer.cam.distance = 1.15
                viewer.cam.azimuth = -40.0
                viewer.cam.elevation = -24.0
            while viewer.is_running() and not quit_requested.is_set():
                if reset_requested.is_set():
                    reset_requested.clear()
                    reset_episode()

                if pause_requested.is_set():
                    pause_requested.clear()
                    paused = not paused

                reward = 0.0
                done = False
                action = np.zeros(environment.action_space.shape, dtype=np.float32)
                if model is not None and not paused:
                    action, _ = model.predict(observation, deterministic=True)
                    observation, reward, terminated, truncated, info = environment.step(action)
                    episode_reward += float(reward)
                    done = bool(terminated or truncated)

                frame = top_view_bgr(
                    environment,
                    (
                        f"Week12 randomized | {info.get('scenario', '-')}",
                        f"action XYZ=({action[0]:+.2f}, {action[1]:+.2f}, {action[2]:+.2f})",
                        f"reward={float(reward):+.3f} success={info.get('is_success', False)}",
                    ),
                )
                if paused:
                    cv2.putText(frame, "PAUSED", (8, 94),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                                 (0, 255, 255), 2, cv2.LINE_AA)
                front_frame = front_view_bgr(environment)
                cv2.imshow("Week12 - Top camera keypoints", frame)
                cv2.imshow("Week12 - Front camera", front_frame)
                viewer.sync()
                key = cv2.waitKey(max(1, int(args.delay * 1000))) & 0xFF
                try:
                    visible = all(cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
                                  for name in ("Week12 - Top camera keypoints", "Week12 - Front camera"))
                except cv2.error:
                    visible = False
                if not visible or key in (ord("q"), ord("Q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                elif key in (ord("r"), ord("R")):
                    reset_episode()
                elif done:
                    print(
                        f"end success={info.get('is_success', False)} | "
                        f"steps={info.get('elapsed_steps')} | reward={episode_reward:.2f}"
                    )
                    time.sleep(0.25)
                    reset_episode()
                time.sleep(0.001)
    finally:
        environment.close()
        cv2.destroyAllWindows()
        time.sleep(1.0)


if __name__ == "__main__":
    main()
