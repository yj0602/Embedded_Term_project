"""Replayable carry starts and physical diagnostics for the sensor-only student."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from .student_policy import HistoryBuffer


STATE_FIELDS = ("_physics_ticks", "_pending", "_failure", "_loaded_grip", "_bilateral_streak_ticks",
                "_released", "_aligned", "_steady_grasp", "tracker")


@dataclass
class CarryStart:
    data: object
    env_state: dict
    camera: tuple
    history: HistoryBuffer
    previous: np.ndarray
    random_state: dict

    @classmethod
    def capture(cls, env, history, previous):
        data = mujoco.MjData(env.model)
        mujoco.mj_copyData(data, env.model, env.data)
        camera = env.observation
        return cls(data, {k: deepcopy(getattr(env, k)) for k in STATE_FIELDS},
                   deepcopy((camera._next_sample, camera._last_seen, camera._detection)),
                   deepcopy(history), previous.copy(), deepcopy(env.np_random.bit_generator.state))

    def restore(self, env):
        mujoco.mj_copyData(env.data, env.model, self.data)
        for key, value in self.env_state.items():
            setattr(env, key, deepcopy(value))
        camera = env.observation
        camera._next_sample, camera._last_seen, camera._detection = deepcopy(self.camera)
        env.np_random.bit_generator.state = deepcopy(self.random_state)
        return deepcopy(self.history), self.previous.copy()


def reset_start(env, seed, spawn=None):
    env.reset(seed=seed, options={"diagnostic_spawn": spawn})
    return HistoryBuffer("transport12"), np.zeros(6, dtype=np.float32)


def replay_starts(env, seed, spawn, prefix, steps):
    """Reconstruct every state from the actual applied prefix and sensor timing."""
    history, action = reset_start(env, seed, spawn)
    bookmarks = {}
    for step in range(max(steps) + 1):
        if step in steps:
            bookmarks[step] = CarryStart.capture(env, history, action)
        if step == max(steps):
            break
        history.append(env.sensor(), action)
        action = prefix[step].copy()
        _, _, term, trunc, _ = env.step(action)
        if term or trunc:
            raise ValueError("Carry start selected after termination")
    return bookmarks


@torch.inference_mode()
def student_action(network, context):
    return network(torch.from_numpy(context[None])).tanh()[0].numpy().copy()


def physical(env):
    center, bottom, cube_rotation, corners = env._physical_snapshot()
    tcp = env.robot.eef_position()
    rotation = env.robot.eef_rotation()
    target = env.target_center_xy_m
    contacts = env.robot.contacts()
    threshold = env.controller.config["success"]["bilateral_and_floor_force_n"]
    grip_target, grip = env.robot.gripper_state()
    joints = env.controller.joint_positions()
    return dict(t=float(env.data.time), bilateral=bool(min(contacts["fixed_n"], contacts["moving_n"]) >= threshold),
                fixed_n=float(contacts["fixed_n"]), moving_n=float(contacts["moving_n"]),
                floor=bool(contacts["floor_n"] >= threshold),
                aperture=grip, grip_target=grip_target, goal_mm=float(np.linalg.norm(center[:2]-target)*1000),
                clearance_mm=float((bottom-env.surface_z_m)*1000),
                margin_mm=float((env.target_side_length_m/2-np.abs(corners[:, :2]-target).max())*1000),
                tcp_mm=(tcp*1000).tolist(), cube_xy_m=center[:2].tolist(),
                relative_mm=(rotation.T @ (center-tcp)*1000).tolist(),
                relative_rot=(rotation.T @ cube_rotation).tolist(),
                wrist_rad=joints[[4, 3]].tolist(),
                wrist_vel_rad_s=env.data.qvel[env.controller.qvel_index][[4, 3]].tolist())


def summarize_steps(env, info, states, rewards, first_loss):
    successful = bool(info["is_success"])
    return dict(success=successful, carried=bool(info["carried"]), placed=bool(info["placed"]),
                released=bool(info["released"]), lifted=bool(info["lifted"]),
                hold_s=float(env.tracker.longest_hold_s), end_reason=info["end_reason"] or "diagnostic_cap",
                time_s=float(env.data.time), first_loss=first_loss,
                drops=next((int(row["drops"]) for row in reversed(states)), 0),
                min_goal_mm=min(s["post"]["goal_mm"] for s in states),
                final_margin_mm=states[-1]["post"]["margin_mm"], steps=len(states), return_sum=float(sum(rewards)))


def rollout_trace(env, network, teacher, history, previous, *, mode="student", cap=750, full=True):
    """Use teacher overrides only on explicitly selected diagnostic or data branches."""
    rows, records, rewards = [], [], []
    first_loss = None
    recent = Counter()
    latest = physical(env)
    had_bilateral = latest["bilateral"] and env.tracker.lifted
    was_loaded = had_bilateral and not latest["floor"]
    last_visible = None
    velocity = np.zeros(3)
    dt = env.control_period_s

    def sample_contact():
        nonlocal first_loss, had_bilateral, was_loaded
        if not env.tracker.lifted or env.tracker.placed:
            return
        contact = env.robot.contacts()
        threshold = env.controller.config["success"]["bilateral_and_floor_force_n"]
        bi = min(contact["fixed_n"], contact["moving_n"]) >= threshold
        floor = contact["floor_n"] >= threshold
        had_bilateral |= bi
        if not was_loaded and bi and not floor:
            was_loaded = env.robot.cube_geometry()[1] - env.surface_z_m >= .010
        if had_bilateral and not bi and first_loss is None:
            first_loss = dict(step=len(rows), **physical(env))
        if was_loaded and floor and not bi:
            recent["drops"] += 1
            was_loaded = False

    env.on_substep = sample_contact
    try:
        for step in range(cap):
            sensor = env.sensor()
            context = history.append(sensor, previous)
            actor = student_action(network, context)
            label, _ = teacher.predict(env._observe(), deterministic=True)
            actions = actor.copy()
            if mode == "expert":
                actions = label
            elif mode == "expert_grip":
                actions[-1] = label[-1]
            prior = latest
            if sensor[30] > .5:
                last_visible = float(env.data.time)
            workspace = env.controller.workspace[:2]
            estimated_cube = workspace[:, 0] + (context[-1, 33:35]+1)*(workspace[:, 1]-workspace[:, 0])/2
            _, reward, term, trunc, info = env.step(actions)
            latest = physical(env)
            dxyz = np.asarray(latest["tcp_mm"]) - prior["tcp_mm"]
            new_velocity = dxyz / dt
            command = info["command"]
            solved = command["solved_xyz_m"]
            row = dict(step=step, pre=prior, post=latest, action=actions.tolist(),
                       student=actor.tolist(), teacher=label.tolist(), lifted=bool(info["lifted"]),
                       carried=bool(info["carried"]), placed=bool(info["placed"]), drops=recent["drops"])
            if full:
                row.update(tcp_delta_mm=dxyz.tolist(), tcp_velocity_mm_s=new_velocity.tolist(),
                           tcp_acceleration_mm_s2=((new_velocity-velocity)/dt).tolist(),
                           sensor=sensor.tolist(), since_visible_s=None if last_visible is None else prior["t"]-last_visible,
                           cube_xy_estimate_error_mm=float(np.linalg.norm(estimated_cube-prior["cube_xy_m"])*1000)
                           if history.memory.seen else None,
                           measured_tcp_sensor_error_mm=float(np.linalg.norm(
                               (env.controller.workspace[:, 0] + (sensor[18:21]+1) *
                                (env.controller.workspace[:, 1]-env.controller.workspace[:, 0])/2)*1000-prior["tcp_mm"])),
                           ik_target_tracking_mm=float(np.linalg.norm(np.asarray(latest["tcp_mm"])-solved*1000))
                           if solved is not None else None, ik_accepted=bool(command["accepted"]))
            rows.append(row)
            # The context contains only 33D sensor history and applied 6D actions.
            records.append((sensor, context, actions.copy(), reward, term, trunc))
            rewards.append(reward)
            previous, velocity = actions, new_velocity
            if term or trunc:
                break
    finally:
        env.on_substep = None
    return summarize_steps(env, info, rows, rewards, first_loss), rows, records


def carry_markers(rows, first_loss):
    """Find usable decision boundaries before the student loses the object."""
    stable = [i for i, r in enumerate(rows) if i > 0 and rows[i-1]["lifted"]
              and r["pre"]["bilateral"] and not r["pre"]["floor"]]
    if not stable:
        return {}
    markers = {"lift": stable[0]}
    if first_loss and not rows[first_loss["step"]]["carried"]:
        prior = [i for i in stable if stable[0] < i <= first_loss["step"] - 3]
        if prior:
            markers["preloss"] = prior[-1]
    lower = [i for i in stable if rows[i-1]["carried"] and rows[i]["pre"]["goal_mm"] < 25]
    if lower:
        markers["lower"] = lower[0]
    boundary = [i for i, r in enumerate(rows) if i > 0 and rows[i-1]["carried"] and r["pre"]["bilateral"]
                and r["pre"]["clearance_mm"] < 8 and r["pre"]["goal_mm"] < 28
                and -10 < r["pre"]["margin_mm"] < 4]
    if boundary:
        markers["boundary"] = boundary[0]
    return markers
