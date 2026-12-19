"""Offline gripper-label self-distillation for the capped 44D simulation expert."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .student_carry import CarryStart


def amount_label(own, lifted, opened):
    """Apply S1 condition (b), which latches after the first voluntary post-lift opening."""
    return opened or (lifted and own > 0.)


def collect_episode(env, teacher, seed):
    obs, reset = env.reset(seed=seed)
    observations, raw, edited, lifted, source = [], [], [], [], []

    def rollout(obs, diagnostic, branch=None, opened=False):
        while True:
            action = np.asarray(teacher.predict(obs, deterministic=True)[0], dtype=np.float32)
            in_lift = bool(env.tracker.lifted)
            transition = not opened and amount_label(float(action[-1]), in_lift, opened)
            if transition and not diagnostic and branch is None:
                branch = (CarryStart.capture(env, None, np.zeros(6, dtype=np.float32)), obs.copy())
            opened |= transition
            observations.append(obs.copy())
            raw.append(action)
            edited.append(opened)
            lifted.append(in_lift)
            source.append(diagnostic)
            executed = action.copy()
            if opened and diagnostic:
                executed[-1] = 1.
            obs, _, terminal, timeout, info = env.step(executed)
            if terminal or timeout:
                return branch, bool(info["is_success"])

    start, baseline_success = rollout(obs, False)
    diagnostic_success = baseline_success
    if start is not None:
        start[0].restore(env)
        _, diagnostic_success = rollout(start[1], True)
    return (dict(obs=np.asarray(observations), raw=np.asarray(raw), edited=np.asarray(edited),
                 lifted=np.asarray(lifted), diagnostic=np.asarray(source)),
            dict(seed=seed, spawn=reset["initial_spawn"], baseline_success=baseline_success,
                 diagnostic_success=diagnostic_success, branched=start is not None))


@torch.no_grad()
def frozen_features(actor, observations):
    return torch.cat([
        actor.latent_pi(actor.extract_features(part, actor.features_extractor))
        for part in torch.from_numpy(observations).split(2048)
    ])


def save_gripper_row(actor, head):
    """Copy the fitted row into the original actor layout without touching the other outputs."""
    with torch.no_grad():
        actor.mu.weight[5].copy_(head.weight[0])
        actor.mu.bias[5].copy_(head.bias[0])


def fit_gripper(actor, train, validation, *, updates=1600, seed=36516):
    actor.eval().requires_grad_(False)
    if not isinstance(actor.mu, nn.Linear) or actor.mu.out_features != 6:
        raise ValueError("Expected a six-output linear actor mean")
    h = frozen_features(actor, train["obs"])
    hv = frozen_features(actor, validation["obs"])
    head = nn.Linear(actor.mu.in_features, 1)
    with torch.no_grad():
        head.weight.copy_(actor.mu.weight[5:6])
        head.bias.copy_(actor.mu.bias[5:6])
        raw = actor.mu(h)[:, 5]
    changed = torch.from_numpy(train["edited"])
    guard = torch.from_numpy(~train["edited"] & train["lifted"] & (train["raw"][:, 5] > -.35))
    classes = [torch.where(mask)[0] for mask in (changed, guard, ~(changed | guard))]
    if any(len(indices) == 0 for indices in classes):
        raise ValueError("Training needs opening, timing-boundary, and preservation states")
    optimizer = torch.optim.Adam(head.parameters(), lr=.003)
    generator = torch.Generator().manual_seed(seed)
    v_edit = torch.from_numpy(validation["edited"])
    v_lift = torch.from_numpy(validation["lifted"])
    v_own = torch.from_numpy(validation["raw"][:, 5])
    v_guard = v_lift & ~v_edit & (v_own > -.35)
    if not v_edit.any() or not v_guard.any():
        raise ValueError("Validation needs examples on both sides of the opening boundary")
    logs, best = [], None
    target_open = float(np.arctanh(.998))
    for step in range(1, updates + 1):
        i, j, k = [pool[torch.randint(len(pool), (n,), generator=generator)]
                   for pool, n in zip(classes, (64, 64, 128), strict=True)]
        a, b, c = head(h[torch.cat((i, j, k))]).flatten().split((64, 64, 128))
        loss = (F.smooth_l1_loss(a, torch.full_like(a, target_open), beta=.25)
                + 3. * F.smooth_l1_loss(b, raw[j], beta=.15)
                + 1.5 * F.smooth_l1_loss(c, raw[k], beta=.25)
                + .3 * F.relu(b).mean())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 400 != 0 and step != updates:
            continue
        with torch.no_grad():
            prediction = head(hv).flatten().tanh()
            open_ratio = float((prediction[v_edit] >= .96).float().mean())
            early_ratio = float((prediction[v_guard] > 0).float().mean())
            unchanged_mae = float((prediction[~v_edit] - v_own[~v_edit]).abs().mean())
        cost = (1 - open_ratio) + 4. * early_ratio + 1.5 * unchanged_mae
        entry = dict(update=step, held_seed_open_at_least_096=open_ratio,
                     held_seed_early_before_original=early_ratio,
                     held_seed_unchanged_grip_mae=unchanged_mae, selection_cost=cost)
        logs.append(entry)
        if best is None or cost < best[0]:
            best = (cost, step, {k: v.detach().clone() for k, v in head.state_dict().items()})
    head.load_state_dict(best[2])
    save_gripper_row(actor, head)
    return dict(selected_update=best[1], history=logs, training_counts=[len(group) for group in classes],
                held_edited=int(v_edit.sum()), held_timing_boundary=int(v_guard.sum()))
