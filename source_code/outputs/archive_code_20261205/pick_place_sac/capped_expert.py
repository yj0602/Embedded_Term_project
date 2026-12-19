"""Rate-capped 44D privileged simulation expert: demonstrations, imitation and recovery checks.

The joint caps are the provisional classroom driver values (`DRIVER_SPEED_LIMITS_RAD_S`), not measured
hardware speeds. Demonstrations follow an unrestricted expert path retimed to the caps and expressed in the
ordinary six actions. The expert being trained acts alone in every evaluation. A state receives labels only
from an episode that completes the full task, so states the labeler cannot recover from get no labels.
"""

import mujoco
import numpy as np
import torch

from .expert_robust import clone_loss
from .rate_curriculum import RateStart, action_for_target, retime_targets

STAGE_NAMES = ("pre_grasp", "grasped", "lifted", "carried", "placed", "released")
FLAGS = ("aligned", "steady_grasp", "lifted", "carried", "placed", "released", "is_success")


def stage(env):
    tracker = env.tracker
    return (5 if env._released else 4 if tracker.placed else 3 if tracker.carried
            else 2 if tracker.lifted else 1 if tracker.grasped else 0)


def capture(env):
    """Physics and tracker state; the expert reads no history, so the student slots stay empty."""
    return RateStart.capture(env, None, np.zeros(6, dtype=np.float32))


def unrestricted_path(env, expert, original, restored_apply, *, limit_steps=750):
    """Roll the original expert with the unrestricted controller from the current state, then restore it.

    Returns (initial joint command, joint targets) when the unrestricted rollout completes the task.
    """
    start = capture(env)
    ctl = env.controller
    initial = env.data.ctrl[ctl.actuators].copy()
    targets, success = [], False
    ctl.apply = original
    try:
        obs = env._observe()
        for _ in range(limit_steps):
            action, _ = expert.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            targets.append(env.data.ctrl[ctl.actuators].copy())
            if term or trunc:
                success = bool(info["is_success"])
                break
    finally:
        ctl.apply = restored_apply
        start.restore(env)
    return (initial, np.asarray(targets)) if success else None


def path_demo(env, initial, targets, *, limits=None, noise=None):
    """Follow the retimed path by the clock from the current state; label each state with the clean action.

    `noise` perturbs only the executed action (never after release). The label is the corrective action
    from the perturbed state toward the scheduled point.
    """
    joints = np.vstack((initial, retime_targets(initial, targets, env.control_period_s, limits)[0]))
    scratch = mujoco.MjData(env.model)
    obs, labels, executed, stages = [], [], [], []
    info, step = {}, 0
    while True:
        obs.append(env._observe())
        stages.append(stage(env))
        label = action_for_target(env, scratch, joints[min(step + 1, len(joints) - 1)])
        action = label if noise is None else np.clip(label + noise(not env._released), -1, 1).astype(np.float32)
        labels.append(label)
        executed.append(action)
        _, _, term, trunc, info = env.step(action)
        step += 1
        if term or trunc:
            break
    return dict(obs=np.asarray(obs, dtype=np.float32), labels=np.asarray(labels, dtype=np.float32),
                executed=np.asarray(executed, dtype=np.float32), stages=np.asarray(stages, dtype=np.int8),
                is_success=bool(info["is_success"]), time_s=float(env.data.time), end_reason=info["end_reason"],
                bursts=0 if noise is None else noise.bursts, scheduled_steps=len(joints) - 1)


def expert_rollout(env, expert, *, noise=None, window=None, record=False):
    """The expert alone acts from the current state. Optional bursts are added only inside `window(env)`."""
    obs = env._observe()
    flags = dict.fromkeys(FLAGS, False)
    start_stage = stage(env)
    rows = dict(obs=[], labels=[], stages=[])
    info = {}
    while True:
        action, _ = expert.predict(obs, deterministic=True)
        action = np.asarray(action, dtype=np.float32)
        if record:
            rows["obs"].append(obs)
            rows["labels"].append(action)
            rows["stages"].append(stage(env))
        executed = action
        if noise is not None:
            active = (not env._released) and (window is None or window(env))
            executed = np.clip(action + noise(active), -1, 1).astype(np.float32)
        obs, _, term, trunc, info = env.step(executed)
        for key in flags:
            flags[key] |= bool(info[key])
        if term or trunc:
            break
    result = dict(**flags, start_stage=STAGE_NAMES[start_stage], time_s=float(env.data.time),
                  end_reason=info["end_reason"], bursts=0 if noise is None else noise.bursts)
    if record:
        result.update(obs=np.asarray(rows["obs"], dtype=np.float32),
                      labels=np.asarray(rows["labels"], dtype=np.float32),
                      stages=np.asarray(rows["stages"], dtype=np.int8))
    return result


def fit(model, obs, actions, *, updates, lr, seed, save_at=(), out=None, batch=256, validation=None):
    """Plain behavior cloning of the SB3 actor mean with the existing clone loss."""
    generator = torch.Generator().manual_seed(seed)
    x, y = torch.from_numpy(obs), torch.from_numpy(actions)
    actor = model.actor
    model.policy.set_training_mode(True)
    optimizer = torch.optim.Adam(actor.parameters(), lr=lr)
    history = []
    for update in range(1, updates + 1):
        index = torch.randint(len(x), (batch,), generator=generator)
        loss = clone_loss(actor, x[index], y[index])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update % 250 == 0 or update in save_at:
            row = dict(update=update, train_loss=float(loss.detach()))
            if validation is not None:
                with torch.no_grad():
                    vx, vy = (torch.from_numpy(v) for v in validation)
                    row["validation_loss"] = float(clone_loss(actor, vx, vy))
                    row["validation_mae"] = float((actor.mu(actor.latent_pi(actor.extract_features(
                        vx, actor.features_extractor))).tanh() - vy).abs().mean())
            history.append(row)
        if update in save_at:
            model.policy.set_training_mode(False)
            path = out / f"policy_bc_{update}.zip"
            if path.exists():
                raise FileExistsError(path)
            model.save(path)
            model.policy.set_training_mode(True)
    model.policy.set_training_mode(False)
    return history
