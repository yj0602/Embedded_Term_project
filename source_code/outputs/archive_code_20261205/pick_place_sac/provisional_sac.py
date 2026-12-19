"""Simulation-only SAC pilot with the archived post-IK joint target rate limits."""

from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .expert_robust import MILESTONES
from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S
from .student_carry import CarryStart, physical, reset_start, student_action
from .student_pilot import save_json
from .student_policy import STUDENT_CONTRACT
from .student_sac import Actor, Critic, Replay, frame, gradient_update, process_memory


def collect_starts(env, network, seeds):
    """Sample physically reached states from a fixed policy under the same limiter."""
    pool = {"pregrasp": [], "lift": []}
    for seed in seeds:
        history, previous = reset_start(env, seed)
        best = np.inf
        pregrasp = None
        for _ in range(320):
            q = env.controller.joint_positions()
            tcp, _, bottom, _, lateral = env._geometry()
            tilt = np.arccos(np.clip(-env.robot.eef_rotation()[2, 0], -1, 1))
            xy = np.linalg.norm(lateral)
            height_error = abs(tcp[2] - bottom - .015)
            if (not env.tracker.grasped and q[5] >= .17 and not env.robot.contacts()["robot_cube_contact"]
                    and xy <= .020 and tilt <= .45 and height_error <= .018):
                score = xy + height_error + .012 * tilt
                if score < best:
                    best = score
                    pregrasp = CarryStart.capture(env, history, previous)
            now = frame(env, history, previous)
            action = student_action(network, now)
            _, _, term, trunc, info = env.step(action)
            if (info["lifted"] and info["bilateral_physics_ticks"] > 0
                    and env._bilateral_streak_ticks * env.model.opt.timestep >= .20 - 1e-9):
                pool["lift"].append((seed, CarryStart.capture(env, history, action)))
                break
            if term or trunc:
                break
            previous = action
        if pregrasp is not None:
            pool["pregrasp"].append((seed, pregrasp))
    if not all(pool.values()):
        raise ValueError(f"Could not collect both curriculum kinds: {[(k, len(v)) for k, v in pool.items()]}")
    return pool


def settling_cost(env, info, prior_q, before_lift, action, weight):
    """One training-only cost for moving arm joints during near-cube closure."""
    engaged = (info["close_readiness"] >= .08 or info["bilateral_physics_ticks"] > 0)
    unsettled = not before_lift and not info["steady_grasp"] and action[5] < -.30
    if not (engaged and unsettled):
        return 0.
    moved = np.abs(env.controller.joint_positions()[:5] - prior_q[:5])
    normalized = moved / (DRIVER_SPEED_LIMITS_RAD_S[:5] * env.control_period_s)
    return -weight * float(np.clip(normalized, 0, 1).mean())


def train(env, network, pool, anchors, directory, *, gamma, settle, seed, steps=1600,
          revisit_pregrasp=False):
    """Use fresh Critic, fresh online Replay and fixed nominal preservation anchors."""
    if not 0. < gamma < 1. or settle < 0. or steps != 1600:
        raise ValueError("Invalid provisional pilot parameters")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    directory.mkdir(exist_ok=False)
    reference = deepcopy(network).requires_grad_(False)
    actor = Actor(network, std=.06, std_max=.08)
    critic = Critic()
    target = deepcopy(critic).requires_grad_(False)
    optimizers = (torch.optim.Adam(actor.parameters(), lr=1e-5), torch.optim.Adam(critic.parameters(), lr=3e-4))
    replay = Replay(steps)
    counters = Counter()
    totals = Counter()
    episodes = []
    clock = (("pregrasp", 180), ("lift", 220), ("official", 750),
             ("pregrasp", 180), ("lift", 220), ("pregrasp", 180), ("lift", 220))
    # Repeat the first observed close opportunities immediately after actor warmup.
    revisit_order = (0, 1, 0, 2, 4, 5)
    slot = 0
    episode = None
    last_loss = None
    for step in range(1, steps + 1):
        if episode is None:
            index = revisit_order[slot] if revisit_pregrasp and slot < len(revisit_order) else slot
            mode, horizon = clock[index % len(clock)]
            slot += 1
            if mode == "official":
                origin = seed + 100
                history, previous = reset_start(env, origin)
                np.testing.assert_array_equal(env.controller.joint_positions(), env._ready_qpos)
                assert env.tracker.initial_clean
            else:
                origin, start = pool[mode][index % len(pool[mode])]
                history, previous = start.restore(env)
            x = frame(env, history, previous)
            age = 0
            episode = dict(mode=mode, seed=origin, first_step=step, start_time_s=float(env.data.time),
                           return_sum=0., stable_grasp_while_active=False, seen_lift=False)
            counters[f"starts_{mode}"] += 1
        with torch.no_grad():
            action = actor.sample(torch.from_numpy(x[None]))[0][0].numpy().copy()
        before_lift = bool(env.tracker.lifted)
        prior_q = env.controller.joint_positions() if settle else None
        _, reward, term, trunc, info = env.step(action)
        extra = settling_cost(env, info, prior_q, before_lift, action, settle) if settle else 0.
        y = frame(env, history, action)
        age += 1
        cut = age >= horizon and not (term or trunc)
        replay.add(x, action, reward + extra, y, (term, trunc, False), cut=cut, lifted=before_lift)
        x = y
        totals.update(info["reward_terms"])
        totals["settling"] += extra
        counters[f"steps_{mode}"] += 1
        episode["return_sum"] += reward + extra
        episode["stable_grasp_while_active"] |= bool(info["steady_grasp"])
        episode["seen_lift"] |= bool(info["lifted"])
        episode["steps"] = age
        episode["end_time_s"] = float(env.data.time)
        episode["success"] = bool(info["is_success"])
        if term or trunc or cut:
            episode["end"] = info["end_reason"] or "curriculum_cut_bootstrap"
            counters[f"completed_{mode}"] += 1
            counters[f"success_{mode}"] += int(info["is_success"])
            episodes.append(episode)
            episode = None
        if step >= 256 and step % 4 == 0:
            counters["critic_updates"] += 1
            update_actor = step >= 384 and counters["critic_updates"] % 2 == 0
            idx = rng.integers(len(anchors), size=48)
            last_loss = gradient_update(actor, critic, target, reference, optimizers, replay.sample(rng),
                                        anchors[idx], update_actor, q_weight=.25, q_normalize=True,
                                        gamma=gamma)
            counters["actor_updates"] += int(update_actor)
        if step in (800, steps):
            delta = sum((p - before).square().sum() for p, before in
                        zip(network.parameters(), reference.parameters(), strict=True)).sqrt().detach()
            report = dict(step=step, gamma=gamma, settling_weight=settle,
                          revisit_pregrasp=revisit_pregrasp,
                          actor_parameter_delta_l2=float(delta), counters=dict(counters),
                          reward_components={k: float(v) for k, v in totals.items()},
                          completed_episodes=episodes, active_episode=episode, last_loss=last_loss, memory=process_memory())
            save_json(directory / f"updates_{step}.json", report)
            with (directory / f"policy_sac_{step}.pt").open("xb") as stream:
                torch.save(dict(contract=STUDENT_CONTRACT, history=True, context="transport12",
                                state=network.state_dict()), stream)
            print(Path(directory).name, step, dict(counters), float(delta), flush=True)
    with (directory / "online_replay.npz").open("xb") as stream:
        np.savez_compressed(stream, **replay.state())
    return report


def evaluate(env, network, seed, spawn):
    history, previous = reset_start(env, seed, spawn)
    flags = dict.fromkeys(MILESTONES, False)
    events = {}
    breaks = []
    losses = 0
    reward_terms = Counter()
    last_held = 0.
    first_release = None
    for _ in range(round(env.max_physics_time_s / env.control_period_s)):
        x = frame(env, history, previous)
        action = student_action(network, x)
        start = float(env.data.time)
        _, _, term, trunc, info = env.step(action)
        now = float(env.data.time)
        tcp, _, _, _, lateral = env._geometry()
        approached = np.linalg.norm(lateral) <= .025 and tcp[2] >= env.surface_z_m + .010
        for key in flags:
            flag = approached if key == "approach" else info[key]
            if flag:
                flags[key] = True
                events.setdefault(key, now)
        _, grip = env.robot.gripper_state()
        if action[5] <= -.75:
            events.setdefault("strong_close_command", start)
        if "strong_close_command" in events and grip <= .12:
            events.setdefault("actual_closed", now)
        if info["released"]:
            if first_release is None:
                first_release = now
            event = None
            if last_held > 0. and info["held_s"] <= 0.:
                event = "hold_reset"
            elif now > first_release and "first_reclosed" not in events and grip < .54:
                events["first_reclosed"] = now
                event = "reclosed"
            if event:
                state = physical(env)
                breaks.append(dict(time_s=now, event=event, aperture=grip, grip_action=float(action[5]),
                                   margin_mm=state["margin_mm"], floor_supported=state["floor"],
                                   robot_contact=bool(info["placement"]["robot_contact"])))
        losses += int(info["contact_loss_events"])
        last_held = info["held_s"]
        reward_terms.update(info["reward_terms"])
        if term or trunc:
            return dict(seed=seed, spawn=spawn, **flags, time_s=now, outcome=info["end_reason"],
                        hold_s=env.tracker.longest_hold_s, events_s=events, hold_events=breaks,
                        airborne_losses=losses, reward_terms={k: float(v) for k, v in reward_terms.items()})
        previous = action
    raise RuntimeError("Official evaluation did not terminate within the physical deadline")
