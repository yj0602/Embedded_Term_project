"""Short, online SAC experiments initialized from a sensor-only student."""

import argparse
from collections import Counter
from contextlib import closing
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .fit_student import balanced_probabilities, encode
from .student_carry import physical, replay_starts, reset_start, student_action
from .student_pilot import PairedEnv, digest, save_json, setup
from .student_policy import HISTORY_FEATURES, STUDENT_CONTRACT, WINDOW, load_student

FEATURE_SHAPE = (WINDOW, HISTORY_FEATURES)
AXIS_WEIGHTS = torch.tensor([2., 2., 2., 1., 1.4, 2.3])
STAGES = ("pre_lift", "carry", "lower", "release", "hold")


class Replay:
    """Online transitions in the student's sensor-derived context representation."""

    def __init__(self, capacity):
        self.contexts = np.empty((capacity, *FEATURE_SHAPE), dtype=np.float32)
        self.next_contexts = np.empty_like(self.contexts)
        self.actions = np.empty((capacity, 6), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.end = np.empty((capacity, 3), dtype=bool)
        # Training-only metadata. A horizon cut keeps bootstrapping; the stage selects a preservation target.
        self.cut = np.zeros(capacity, dtype=bool)
        self.lifted = np.zeros(capacity, dtype=bool)
        self.demonstration = np.zeros(capacity, dtype=bool)
        self.size = self.index = 0

    def add(self, x, action, reward, y, ends, *, cut=False, lifted=False, demonstration=False):
        if (x.shape != FEATURE_SHAPE or y.shape != FEATURE_SHAPE or action.shape != (6,)
                or not np.isfinite([*action, reward]).all() or np.max(np.abs(action)) > 1
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("Invalid student transition")
        np.testing.assert_array_equal(y[-1, -6:], action)
        i = self.index
        self.contexts[i], self.actions[i], self.rewards[i], self.next_contexts[i], self.end[i] = (
            x, action, reward, y, ends)
        self.cut[i], self.lifted[i] = cut, lifted
        self.demonstration[i] = demonstration
        self.index = (i+1) % len(self.contexts)
        self.size = min(self.size+1, len(self.contexts))

    def sample(self, rng, batch=96, *, with_stage=False, expert_fraction=0.):
        if expert_fraction:
            marked = self.demonstration[:self.size]
            online, expert = np.flatnonzero(~marked), np.flatnonzero(marked)
            if not len(online) or not len(expert):
                raise ValueError("Mixed batches require both online and demonstration transitions")
            n = round(batch * expert_fraction)
            i = np.r_[rng.choice(online, batch-n), rng.choice(expert, n)]
            rng.shuffle(i)
        else:
            i = rng.integers(self.size, size=batch)
        # The physical deadline, a terminal state and an ungripped landing end the target.
        data = (self.contexts[i], self.actions[i], self.rewards[i], self.next_contexts[i],
                (~self.end[i].any(axis=1, keepdims=True)).astype(np.float32))
        tensors = [torch.from_numpy(value) for value in data]
        return (tensors, torch.from_numpy(self.lifted[i])) if with_stage else tensors

    def state(self):
        n = self.size
        return dict(contexts=self.contexts[:n].copy(), next_contexts=self.next_contexts[:n].copy(),
                    actions=self.actions[:n].copy(), rewards=self.rewards[:n].copy(), end=self.end[:n].copy(),
                    cut=self.cut[:n].copy(), lifted=self.lifted[:n].copy(),
                    demonstration=self.demonstration[:n].copy(), index=self.index, capacity=len(self.actions))

    def load(self, saved):
        n = len(saved["actions"])
        if n > len(self.actions):
            raise ValueError("Saved replay exceeds the new capacity")
        grew = n == saved.get("capacity", n) and n < len(self.actions)
        order = np.roll(np.arange(n), -saved["index"]) if grew else slice(None)
        for key in ("contexts", "next_contexts", "actions", "rewards", "end", "cut", "lifted"):
            getattr(self, key)[:n] = saved[key][order]
        self.demonstration[:n] = saved.get("demonstration", np.zeros(n, bool))[order]
        self.size = n
        self.index = saved["index"] if n == len(self.actions) else n


def process_memory():
    """Peak working set and commit of this process (Windows), for OOM monitoring."""
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged",
                                                      "nonpaged", "commit", "peak_commit")]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return dict(working_set_mib=counters.ws // 2**20, peak_working_set_mib=counters.peak_ws // 2**20,
                    commit_mib=counters.commit // 2**20, peak_commit_mib=counters.peak_commit // 2**20)
    except (AttributeError, OSError):
        return None


class Actor(nn.Module):
    def __init__(self, student, std=.16, std_max=math.exp(-1.2)):
        super().__init__()
        self.student = student
        self.log_std = nn.Parameter(torch.full((6,), math.log(std)))
        self.log_std_max = math.log(std_max)

    def sample(self, context):
        mean = self.student(context)
        log_std = self.log_std.clamp(-3.2, self.log_std_max)
        eps = torch.randn_like(mean)
        latent = mean + log_std.exp() * eps
        gaussian = -.5 * (eps.square() + math.log(2*math.pi)) - log_std
        correction = 2 * (math.log(2) - latent - F.softplus(-2*latent))
        return latent.tanh(), (gaussian-correction).sum(dim=1, keepdim=True)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(WINDOW*HISTORY_FEATURES+6, 192), nn.LayerNorm(192),
                                                  nn.SiLU(), nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 1))
                                   for _ in range(2))

    def forward(self, x, action):
        joined = torch.cat((x.flatten(1), action), dim=1)
        return torch.cat([head(joined) for head in self.heads], dim=1)


def conflict_coefficient(sac_gradient, behavior_gradient):
    """Coefficient of the SAC component opposing the behavior gradient."""
    dot = sac_gradient.dot(behavior_gradient)
    norm_sq = behavior_gradient.dot(behavior_gradient)
    return float(dot / norm_sq) if dot < 0 and norm_sq > 0 else 0.


def gradient_update(actor, critic, target, reference, optimizers, batch, anchors, update_actor,
                    *, q_weight=1., preserve=None, q_normalize=False, gradient_audit=None,
                    q_gradient_cap=0., gradient_project=False, gamma=.99):
    """One critic step and optionally one actor step.

    `preserve(student, x)` replaces the default anchor deviation term with a
    caller-defined behavior-preservation/BC loss. `q_weight=0` removes the
    critic from the actor objective, leaving only that supervised term (ablation).
    """
    actor_opt, critic_opt = optimizers
    x, a, reward, y, bootstrap = batch
    alpha = .012
    with torch.no_grad():
        next_a, next_logp = actor.sample(y)
        target_q = .25 * reward + gamma * bootstrap * (target(y, next_a).min(dim=1, keepdim=True).values
                                                      - alpha * next_logp)
    q = critic(x, a)
    critic_loss = F.smooth_l1_loss(q, target_q.expand_as(q))
    critic_opt.zero_grad()
    critic_loss.backward()
    torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.)
    critic_opt.step()
    with torch.no_grad():
        for dst, src in zip(target.parameters(), critic.parameters(), strict=True):
            dst.lerp_(src, .01)
    if not update_actor:
        return float(critic_loss.detach()), None
    critic.requires_grad_(False)
    if q_weight:
        sampled, logp = actor.sample(x)
        q = critic(x, sampled).min(dim=1, keepdim=True).values
        # Preserve the entropy/Q tradeoff when adjusting the SAC term against BC.
        scale = q.abs().mean().detach().clamp_min(.05) if q_normalize else 1.
        sac_loss = q_weight * (alpha * logp - q).mean() / scale
    if preserve is None:
        states = torch.cat((x[:48], anchors), dim=0)
        with torch.no_grad():
            original = reference(states).tanh()
        deviation = (actor.student(states).tanh() - original).square()
        behavior_loss = 4. * (deviation * torch.tensor([1., 1., 1., 1., 1., 2.])).mean()
    else:
        behavior_loss = preserve(actor.student, x)
    actor_loss = behavior_loss
    if q_weight:
        mix = 1.
        opposing = 0.
        if gradient_audit is not None or q_gradient_cap or gradient_project:
            params = tuple(actor.student.parameters())
            sac_grad = torch.cat([g.flatten() for g in torch.autograd.grad(sac_loss, params, retain_graph=True)])
            bc_grad = torch.cat([g.flatten() for g in torch.autograd.grad(behavior_loss, params, retain_graph=True)])
            sac_norm, bc_norm = float(sac_grad.norm()), float(bc_grad.norm())
            if gradient_project:
                opposing = conflict_coefficient(sac_grad, bc_grad)
            adjusted = sac_grad - opposing * bc_grad if opposing else sac_grad
            adjusted_norm = float(adjusted.norm())
            cap_bootstrap = bool(q_gradient_cap and bc_norm <= 1e-12)
            if cap_bootstrap:
                # An exact behavior match has no ratio denominator. Use the
                # same cap fraction of the SAC step to leave that fixed point.
                mix = min(1., q_gradient_cap)
            elif q_gradient_cap:
                mix = min(1., q_gradient_cap * bc_norm / max(adjusted_norm, 1e-12))
            if gradient_audit is not None:
                gradient_audit.update(sac_norm=sac_norm, behavior_norm=bc_norm, multiplier=mix,
                                      cap_bootstrap=cap_bootstrap,
                                      cosine=float(F.cosine_similarity(sac_grad, bc_grad, dim=0)),
                                      adjusted_dot=float(adjusted.dot(bc_grad)),
                                      adjusted_cosine=float(F.cosine_similarity(adjusted, bc_grad, dim=0)),
                                      adjusted_sac_norm=adjusted_norm, projected=opposing < 0.,
                                      reward_abs_mean=float(reward.abs().mean()), q_abs_mean=float(q.detach().abs().mean()),
                                      target_abs_mean=float(target_q.abs().mean()), entropy=float(-logp.detach().mean()))
        # The detached scalar implements the vector projection in the mean
        # network. The entropy parameter receives only the scaled SAC gradient.
        actor_loss = (1. - mix * opposing) * behavior_loss + mix * sac_loss
    actor_opt.zero_grad()
    actor_loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
    actor_opt.step()
    critic.requires_grad_(True)
    return float(critic_loss.detach()), float(actor_loss.detach())


def existing_success_contexts(paths):
    all_frames = []
    for p in paths:
        summary = json.loads((p.parent/"summary.json").read_text(encoding="utf8"))
        seeds = [r["seed"] for r in summary["episodes"] if r["is_success"]]
        with np.load(p) as archive:
            mask = np.isin(archive["episode"], seeds)
            x = encode(archive["obs"], archive["applied"], archive["episode"], True, "transport12")
            all_frames.append(x[mask])
    x = np.concatenate(all_frames)
    if not len(x):
        raise ValueError("No training success contexts to preserve")
    return torch.from_numpy(x)


def make_pool(env, roots, *, require_feasible_lifts=False):
    train, validation = [], []
    for root in roots:
        for path in sorted(root.glob("*/result.json")):
            result = json.loads(path.read_text(encoding="utf8"))
            chosen = {name: b["index"] for name, b in result["branches"].items()
                      if b["restore_exact"] and (name == "lift" or b["expert"]["carried"])}
            if not chosen:
                continue
            with np.load(path.parent/"prefix.npz") as archive:
                starts = replay_starts(env, result["seed"], result["spawn"], archive["action"], set(chosen.values()))
            held_out = result["seed"] % 4 == 0
            bucket = validation if held_out else train
            bucket.extend((result["seed"], kind, starts[step]) for kind, step in chosen.items()
                          if held_out or not require_feasible_lifts or result["branches"][kind]["expert"]["carried"])
    if not train or not validation:
        raise ValueError("Expected disjoint training and validation carry snapshots")
    return train, validation


def curriculum_drop(env, info, mode):
    if mode == "official" or not info["lifted"] or info["placed"]:
        return False
    limits = env.controller.config["success"]
    grounded = info["placement"]["floor_n"] >= limits["bilateral_and_floor_force_n"]
    return bool(grounded and info["bilateral_physics_ticks"] == 0)


def frame(env, history, previous):
    return history.append(env.sensor(), previous)


def balanced_start_kind(counts, pool, weights=None):
    """Use recorded exposure instead of counting episodes of unequal lengths."""
    weights = weights or {"lift": .78, "preloss": .08, "lower": .07, "boundary": .04, "official": .03}
    available = {mode for _, mode, _ in pool} | {"official"}
    return min((mode for mode in weights if mode in available and weights[mode] > 0),
               key=lambda mode: counts.get(f"step_{mode}", 0) / weights[mode])


def stage_of(env):
    tracker = env.tracker
    if not tracker.lifted:
        return "pre_lift"
    if env._released:
        return "hold"
    return "release" if tracker.placed else "lower" if tracker.carried else "carry"


def placement_shaping(before, after, info, action, previous, *, placed_before, released_before):
    """Training-only shaping from simulator truth. PlacementTracker and is_success are untouched.

    Distances are in millimetres. Each term rewards a measurable part of the
    official condition: grip until floor contact, centre before lowering,
    footprint inside the target, then a full opening that stays open.
    """
    terms = {}
    if not info["lifted"]:
        return 0., terms
    if before["bilateral"] and not before["floor"] and not info["placed"]:
        off_center = min(max(after["goal_mm"] - 8., 0.) / 10., 1.)
        terms["off_center_lowering"] = -.03 * max(before["clearance_mm"] - after["clearance_mm"], 0.) * off_center
    if info["carried"] and before["bilateral"] and before["clearance_mm"] < 15 and not released_before:
        clip = lambda margin: min(max(margin, -20.), 6.)
        terms["footprint_margin"] = .04 * (clip(after["margin_mm"]) - clip(before["margin_mm"]))
    if info["placed"] and not placed_before:
        terms["placed_inside"] = 3. if after["margin_mm"] >= 1. else -1.
    if before["bilateral"] and not after["bilateral"] and not info["placed"]:
        terms["unplaced_release"] = -2.
    if info["released"]:
        opened = after["aperture"] >= .54
        terms["open_hold"] = (.10 if opened and after["margin_mm"] >= 0 else 0.) - (0. if opened else .25) \
            - .15 * (1. - float(action[5]))
    if not info["placed"]:
        terms["carry_smooth"] = -.03 * abs(float(action[3])) - .02 * float(np.square(action[:5] - previous[:5]).sum())
    return float(sum(terms.values())), terms


def check_recovery(archive):
    """The stored expert recovery must form one consistent sensor-history chain."""
    obs, history, action = archive["obs"], archive["history"], archive["action"]
    n = len(action)
    if not n or any(archive[key].shape != shape for key, shape in
                    dict(obs=(n, 33), next_obs=(n, 33), history=(n, *FEATURE_SHAPE),
                         next_history=(n, *FEATURE_SHAPE), action=(n, 6), reward=(n,),
                         terminated=(n,), truncated=(n,)).items()):
        raise ValueError("Invalid expert recovery array shapes")
    if any(not np.isfinite(archive[key]).all() for key in ("history", "next_history", "action", "reward")):
        raise ValueError("Non-finite expert recovery transition")
    np.testing.assert_array_equal(history[:, -1, :33], obs)
    np.testing.assert_array_equal(archive["next_history"][:, -1, :33], archive["next_obs"])
    np.testing.assert_array_equal(archive["next_history"][:, :-1], history[:, 1:])
    np.testing.assert_array_equal(archive["next_history"][:-1], history[1:])
    np.testing.assert_array_equal(archive["next_obs"][:-1], obs[1:])
    np.testing.assert_array_equal(history[1:, -1, -6:], action[:-1])
    np.testing.assert_array_equal(archive["next_history"][:, -1, -6:], action)
    ends = archive["terminated"] | archive["truncated"]
    if (ends[:-1].any() or np.abs(action).max() > 1 or np.abs(obs).max() > 1
            or np.abs(archive["next_obs"]).max() > 1):
        raise ValueError("Inconsistent expert recovery transitions")
    return len(action)


def successful_replay(roots):
    """Load complete, successful teacher branches outside the snapshot validation split."""
    examples, sources = [], []
    for root in roots:
        for path in sorted(root.glob("*/result.json")):
            result = json.loads(path.read_text(encoding="utf8"))
            if result["seed"] % 4 == 0:
                continue
            for name, branch in result["branches"].items():
                expert = branch.get("expert")
                if not expert or not expert["success"] or not branch["restore_exact"]:
                    continue
                archive_path = path.parent / f"{name}_expert.npz"
                with np.load(archive_path) as archive:
                    n = check_recovery(archive)
                    if (not archive["terminated"][-1] or archive["truncated"][-1]
                            or expert["end_reason"] != "success" or expert["hold_s"] < 2 - 1e-8
                            or expert["steps"] != n
                            or not np.isclose(archive["reward"].sum(), expert["return_sum"], rtol=0, atol=1e-8)):
                        raise ValueError(f"Inconsistent successful expert episode: {archive_path}")
                    examples.append({key: archive[key] for key in ("history", "next_history", "action", "reward",
                                                                    "terminated", "truncated")})
                    sources.append(dict(path=str(archive_path), sha256=digest(archive_path), rows=n))
    if not examples:
        raise ValueError("No compatible successful expert recoveries")
    return examples, sources


def late_phase(rows):
    """Phase index (4 carry .. 7 hold) of each recorded expert decision, from the previous step's flags."""
    phases = []
    for i, row in enumerate(rows):
        prior = rows[i-1] if i else dict(row, post=row["pre"])
        state = prior["post"]
        released = prior["placed"] and state["aperture"] >= .54 and not state["bilateral"]
        phases.append(7 if released else 6 if prior["placed"] else 5 if prior["carried"] else 4)
    return np.asarray(phases)


def supervision_data(args):
    """Pre-lift incumbent actions plus late-phase teacher labels from existing archives only."""
    report = {}
    pre_x, pre_y, pre_ids = [], [], []
    late = {"demos": [], "visits": [], "recovery": []}
    for path in args.prelift_visits:
        study = json.loads((path.parent/"summary.json").read_text(encoding="utf8"))
        if study["student_sha256"] != digest(args.prelift_student):
            raise ValueError(f"Pre-lift visits were not collected by the preserved student: {path}")
        with np.load(path) as src:
            x = encode(src["obs"], src["applied"], src["episode"], True, "transport12")
            early = src["phase"] < 4
            pre_x.append(x[early]), pre_y.append(src["applied"][early]), pre_ids.append(src["episode"][early])
            lateness = src["phase"] >= 4
            late["visits"].append((x[lateness], src["label"][lateness], src["phase"][lateness],
                                   src["episode"][lateness], np.ones(lateness.sum())))
    for path in args.bc_demos:
        with np.load(path) as src:
            x = encode(src["obs"], src["applied"], src["episode"], True, "transport12")
            np.testing.assert_array_equal(src["applied"], src["label"])
            lateness = src["phase"] >= 4
            late["demos"].append((x[lateness], src["label"][lateness], src["phase"][lateness],
                                  src["episode"][lateness], np.ones(lateness.sum())))
    verified = 0
    for root in args.bc_recovery:
        for result_path in sorted(root.glob("*/result.json")):
            result = json.loads(result_path.read_text(encoding="utf8"))
            if getattr(args, "exclude_snapshot_validation", False) and result["seed"] % 4 == 0:
                continue
            for name, branch in result["branches"].items():
                outcome = branch.get("expert")
                if not outcome or not outcome["carried"]:
                    continue
                with np.load(result_path.parent/f"{name}_expert.npz") as src:
                    verified += check_recovery(src)
                    rows = json.loads((result_path.parent/f"{name}_expert_trace.json").read_text(encoding="utf8"))
                    phase = late_phase(rows)
                    key = result["seed"] * 10 + ("lift", "preloss", "lower", "boundary").index(name)
                    late["recovery"].append((src["history"], src["action"], phase, np.full(len(phase), key),
                                             np.full(len(phase), 1. if outcome["success"] else .5)))
    report["recovery_verified_transitions"] = verified
    pre = [np.concatenate(v) for v in (pre_x, pre_y, pre_ids)]
    held = pre[2] % 13 == 0
    data = dict(pre=(torch.from_numpy(pre[0][~held]), torch.from_numpy(pre[1][~held])),
                pre_val=(torch.from_numpy(pre[0][held]), torch.from_numpy(pre[1][held])))
    xs, ys, ps, hold, sources = [], [], [], [], []
    mass = dict(demos=.35, recovery=.40, visits=.25)
    phase_weights = np.array([0, 0, 0, 0, 1., 1.5, 1.5, 1.2])
    val_x, val_y = [], []
    for name, parts in late.items():
        x, y, phase, ids, quality = [np.concatenate(v) for v in zip(*parts, strict=True)]
        held = (ids % 13 == 0) if name == "demos" else np.zeros(len(ids), bool)
        val_x.append(x[held]), val_y.append(y[held])
        x, y, phase, ids, quality = x[~held], y[~held], phase[~held], ids[~held], quality[~held]
        p = balanced_probabilities(phase, ids, phase_weights) * quality
        xs.append(x), ys.append(y), ps.append(mass[name] * p / p.sum())
        hold.append(x[(phase == 7) & (y[:, 5] >= .96)])
        sources.append(name)
        report[f"late_{name}"] = dict(rows=len(y), episodes=len(np.unique(ids)),
                                      phase_rows={str(k): int(v) for k, v in zip(*np.unique(phase, return_counts=True))})
    data["late"] = (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys).astype(np.float32)),
                    np.concatenate(ps) / np.concatenate(ps).sum())
    data["late_val"] = (torch.from_numpy(np.concatenate(val_x)), torch.from_numpy(np.concatenate(val_y).astype(np.float32)))
    data["hold"] = torch.from_numpy(np.concatenate(hold))
    report.update(prelift_rows=len(data["pre"][1]), prelift_validation_rows=len(data["pre_val"][1]),
                  late_rows=len(data["late"][1]), late_validation_rows=len(data["late_val"][1]),
                  demonstration_replay_rows=0)
    return data, report


def make_preserve(data, references, args, rng, holder):
    """Behavior preservation (incumbent outputs) plus teacher BC on late phases, added to the actor loss."""
    keep_axes = torch.tensor([1., 1., 1., 1., 1., 2.])
    pre_x, pre_y = data["pre"]
    late_x, late_y, late_p = data["late"]

    def preserve(student, x):
        lifted = holder["lifted"][:64]
        states = x[:64]
        with torch.no_grad():
            target = torch.where(lifted[:, None], references["post"](states).tanh(), references["pre"](states).tanh())
        keep = ((student(states).tanh() - target).square() * keep_axes).mean()
        i = torch.from_numpy(rng.integers(len(pre_y), size=64))
        pre = ((student(pre_x[i]).tanh() - pre_y[i]).square() * AXIS_WEIGHTS).mean()
        j = torch.from_numpy(rng.choice(len(late_y), size=64, p=late_p))
        raw, label = student(late_x[j]), late_y[j]
        bc = ((raw.tanh() - label).square() * AXIS_WEIGHTS).mean()
        saturated = label[:, 5].abs() > .9
        if saturated.any():
            # Holding the official 0.54 rad opening needs a command near +1; a log-space term resolves 0.9 vs 0.99.
            bc = bc + .1 * F.smooth_l1_loss(raw[saturated, 5], label[saturated, 5].clamp(-.995, .995).atanh())
        hold = raw.new_zeros(())
        if "hold" in references and len(data["hold"]):
            k = rng.integers(len(data["hold"]), size=32)
            states = data["hold"][k]
            with torch.no_grad():
                desired = references["hold"](states)[:, 5].tanh()
            supported = desired >= .96
            if supported.any():
                hold = F.mse_loss(student(states[supported])[:, 5].tanh(), desired[supported])
        holder["terms"] = dict(keep=float(keep.detach()), prelift=float(pre.detach()),
                               late_bc=float(bc.detach()), hold=float(hold.detach()))
        return args.keep_weight * keep + args.prelift_weight * pre + args.bc_weight * bc + 2. * hold

    return preserve


@torch.no_grad()
def supervision_error(network, data):
    out = {}
    for key in ("pre_val", "late_val"):
        x, y = data[key]
        if len(y):
            error = (network(x).tanh() - y).abs()
            out[key] = dict(mae=float(error.mean()), mae_by_axis=error.mean(dim=0).tolist())
    return out


def assess(env, network, pool):
    rows = []
    for seed, mode, start in pool:
        history, previous = start.restore(env)
        for _ in range(310):
            action = student_action(network, frame(env, history, previous))
            _, _, term, trunc, info = env.step(action)
            previous = action
            drop = curriculum_drop(env, info, mode)
            if term or trunc or drop:
                break
        rows.append(dict(seed=seed, mode=mode, time_s=float(env.data.time), landed_without_grip=drop,
                         carried=bool(info["carried"]), placed=bool(info["placed"]), success=bool(info["is_success"]),
                         hold_s=float(env.tracker.longest_hold_s)))
    return rows


def train(env, args, network, train_pool, validation_pool, anchors):
    rng = np.random.default_rng(args.seed)
    lifts = [start for start in train_pool if start[1] == "lift"]
    specials = [start for start in train_pool if start[1] != "lift"]
    actor = Actor(network)
    reference = deepcopy(network).requires_grad_(False)
    critic = Critic()
    target = deepcopy(critic).requires_grad_(False)
    opt = (torch.optim.Adam(actor.parameters(), lr=2e-5), torch.optim.Adam(critic.parameters(), lr=3e-4))
    replay = Replay(args.steps)
    counters = Counter()
    reports = []
    if args.baseline_assessment is None:
        baseline = assess(env, reference, validation_pool)
    else:
        baseline = json.loads(args.baseline_assessment.read_text(encoding="utf8"))
        assert [(row["seed"], row["mode"]) for row in baseline] == [(seed, mode) for seed, mode, _ in validation_pool]
    save_json(args.run_dir/"curriculum_baseline.json", baseline)
    last_actor_loss = None
    info = None
    for step in range(1, args.steps+1):
        if info is None:
            draw = rng.random()
            chosen = balanced_start_kind(counters, train_pool) if args.curriculum == "balanced" else None
            age = 0
            if chosen == "official" or (chosen is None and draw < .20):
                mode = "official"
                history, previous = reset_start(env, int(rng.integers(30250, 30300)))
            else:
                if chosen is not None:
                    choices = [start for start in train_pool if start[1] == chosen]
                else:
                    choices = specials if args.curriculum == "mixed" and specials and draw >= .65 else lifts
                _, mode, start = choices[int(rng.integers(len(choices)))]
                history, previous = start.restore(env)
            counters[f"start_{mode}"] += 1
            x = frame(env, history, previous)
        with torch.no_grad():
            action = actor.sample(torch.from_numpy(x[None]))[0][0].numpy().copy()
        _, reward, term, trunc, info = env.step(action)
        y = frame(env, history, action)
        age += 1
        drop = curriculum_drop(env, info, mode)
        cut = args.curriculum == "balanced" and age == 160 and not (term or trunc or drop)
        replay.add(x, action, reward, y, (term, trunc, drop or cut))
        counters[f"step_{mode}"] += 1
        counters["environment_reward_steps"] += 1
        x = y
        if term or trunc or drop or cut:
            counters["official_terminal"] += int(term)
            counters["official_deadline"] += int(trunc)
            counters["curriculum_drop_cut"] += int(drop)
            counters["curriculum_horizon_cut"] += int(cut)
            counters["complete_success"] += int(info["is_success"])
            info = None
        if step >= 256 and step % 4 == 0:
            counters["critic_updates"] += 1
            actor_turn = counters["critic_updates"] % 2 == 0 and step >= 384
            anchor = anchors[rng.integers(len(anchors), size=48)]
            q_loss, actor_loss = gradient_update(actor, critic, target, reference, opt,
                                                 replay.sample(rng), anchor, actor_turn)
            if actor_loss is not None:
                last_actor_loss = actor_loss
            counters["actor_updates"] += int(actor_turn)
        if step % args.save_every == 0 or step == args.steps:
            with (args.run_dir/f"policy_sac_{step}.pt").open("xb") as stream:
                torch.save(dict(contract=STUDENT_CONTRACT, history=True, context="transport12",
                                state=network.state_dict()), stream)
            summary = dict(step=step, **counters, critic_loss=q_loss if step >= 256 else None,
                           actor_loss=last_actor_loss,
                           log_std=actor.log_std.detach().tolist(),
                           actor_parameter_delta_l2=float(torch.stack([
                               (a-b).detach().square().sum()
                               for a, b in zip(network.parameters(), reference.parameters(), strict=True)]).sum().sqrt()))
            save_json(args.run_dir/f"updates_{step}.json", summary)
            reports.append(summary)
            print(summary, flush=True)
    save_json(args.run_dir/"curriculum_final.json", assess(env, network, validation_pool))
    n = replay.size
    with (args.run_dir/"online_replay.npz").open("xb") as stream:
        np.savez_compressed(stream, contexts=replay.contexts[:n], next_contexts=replay.next_contexts[:n],
                            actions=replay.actions[:n], environment_rewards=replay.rewards[:n], endings=replay.end[:n])
    save_json(args.run_dir/"training.json", dict(curriculum=args.curriculum, checkpoint_sha256=digest(args.student),
                                                train_starts=[(seed, mode) for seed, mode, _ in train_pool],
                                                validation_starts=[(seed, mode) for seed, mode, _ in validation_pool],
                                                anchor_rows=len(anchors), demonstration_replay_rows=0, checkpoints=reports))


def parse_exposure(text):
    weights = {k: float(v) for k, v in (item.split("=") for item in text.split(","))}
    if set(weights) - {"official", "lift", "preloss", "lower", "boundary"} or min(weights.values()) < 0:
        raise ValueError(f"Invalid exposure weights {text}")
    return weights


def train_exposure(env, args, network, train_pool, validation_pool, data):
    """SAC with exposure-balanced starts, optional placement shaping and a BC-regularized actor.

    The actor always acts from its own sensor history; teacher labels enter
    only the supervised term of the loss and are never executed.
    """
    rng = np.random.default_rng(args.seed)
    weights = parse_exposure(args.exposure)
    actor = Actor(network, std=args.explore_std, std_max=args.explore_std_max)
    references = dict(post=load_student(args.postlift_student).network.requires_grad_(False) if args.postlift_student
                      else deepcopy(network).requires_grad_(False),
                      pre=load_student(args.prelift_student).network.requires_grad_(False))
    if args.hold_student:
        references["hold"] = load_student(args.hold_student).network.requires_grad_(False)
    initial = deepcopy(network).requires_grad_(False)
    critic = Critic()
    target = deepcopy(critic).requires_grad_(False)
    opt = (torch.optim.Adam(actor.parameters(), lr=args.actor_lr), torch.optim.Adam(critic.parameters(), lr=3e-4))
    demonstrations, demo_sources = data.get("expert_replay", ([], [])) if args.expert_fraction else ([], [])
    n_demo = sum(source["rows"] for source in demo_sources)
    if args.expert_fraction and (args.placement_shaping or not n_demo):
        raise ValueError("Expert replay requires matching unmodified environment rewards and verified demonstrations")
    replay = Replay(args.steps + n_demo)
    compatibility = dict(placement_shaping=args.placement_shaping, expert_fraction=args.expert_fraction,
                         expert_sha256=[source["sha256"] for source in demo_sources],
                         prelift_sha256=digest(args.prelift_student),
                         hold_sha256=digest(args.hold_student) if args.hold_student else None,
                         exploration_max=args.explore_std_max,
                         calibration_sha256=digest(args.calibration),
                         control_sha256=digest(args.control or args.teacher.parent / "policy_control.yaml"))
    counters, shaping_sum, reports = Counter(), Counter(), []
    start = 0
    if args.resume_state:
        saved = torch.load(args.resume_state, weights_only=False, map_location="cpu")
        if saved.get("compatibility") is not None and saved["compatibility"] != compatibility:
            raise ValueError("Checkpoint replay reward, sensor or preservation configuration changed")
        if saved.get("compatibility") is None and args.expert_fraction:
            raise ValueError("Cannot resume unversioned replay as a demonstration run")
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        target.load_state_dict(saved["target"])
        for optimizer, state in zip(opt, saved["optimizers"], strict=True):
            optimizer.load_state_dict(state)
        references["post"].load_state_dict(saved["reference_post"])
        initial.load_state_dict(saved["initial"])
        replay.load(saved["replay"])
        counters.update(saved["counters"])
        shaping_sum.update(saved["shaping"])
        reports = saved["reports"]
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        start = saved["step"]
        if start >= args.steps:
            raise ValueError("Resumed state already reached the requested steps")
        restored = {k[len("student."):]: v for k, v in saved["actor"].items() if k.startswith("student.")}
        if any(not torch.equal(v, restored[k]) for k, v in network.state_dict().items()):
            raise RuntimeError("Actor restore failed")
        # The saved state ends between decisions; training resumes with a new episode start.
        save_json(args.run_dir/"resumed_from.json", dict(state=str(args.resume_state), step=start,
                                                          replay_rows=replay.size, counters=dict(counters)))
    else:
        for archive in demonstrations:
            for x_demo, action_demo, reward_demo, y_demo, term_demo, trunc_demo in zip(
                    *(archive[key] for key in ("history", "action", "reward", "next_history", "terminated",
                                               "truncated")), strict=True):
                replay.add(x_demo, action_demo, reward_demo, y_demo, (term_demo, trunc_demo, False),
                           lifted=True, demonstration=True)
        if args.baseline_assessment is None:
            baseline = assess(env, network, validation_pool)
        else:
            baseline = json.loads(args.baseline_assessment.read_text(encoding="utf8"))
            assert [(row["seed"], row["mode"]) for row in baseline] == [(seed, mode) for seed, mode, _ in validation_pool]
        save_json(args.run_dir/"curriculum_baseline.json", baseline)
    holder = {}
    gradient_metrics = {}
    gradient_totals = Counter()
    preserve = make_preserve(data, references, args, rng, holder)
    q_loss = actor_loss = None
    info = None
    for step in range(start+1, args.steps+1):
        if info is None:
            mode = balanced_start_kind(counters, train_pool, weights)
            if mode == "official":
                history, previous = reset_start(env, int(rng.integers(args.official_first, args.official_first+100)))
            else:
                choices = [s for s in train_pool if s[1] == mode]
                history, previous = choices[int(rng.integers(len(choices)))][2].restore(env)
            counters[f"start_{mode}"] += 1
            horizon = args.official_horizon if mode == "official" else args.horizon
            age = released_age = 0
            x = frame(env, history, previous)
            before = physical(env)
        stage = stage_of(env)
        lifted_before, placed_before, released_before = env.tracker.lifted, env.tracker.placed, env._released
        with torch.no_grad():
            action = actor.sample(torch.from_numpy(x[None]))[0][0].numpy().copy()
        _, reward, term, trunc, info = env.step(action)
        after = physical(env)
        if args.placement_shaping:
            bonus, terms = placement_shaping(before, after, info, action, previous, placed_before=placed_before,
                                             released_before=released_before)
            reward += bonus
            shaping_sum.update(terms)
        y = frame(env, history, action)
        age += 1
        released_age = released_age + 1 if env._released else 0
        drop = curriculum_drop(env, info, mode)
        # A failed release would otherwise idle until the horizon and dominate the replay.
        cut = (age >= horizon or released_age > args.hold_limit) and not (term or trunc or drop)
        replay.add(x, action, reward, y, (term, trunc, drop), cut=cut, lifted=lifted_before)
        counters[f"step_{mode}"] += 1
        counters[f"stage_{stage}"] += 1
        counters["environment_reward_steps"] += 1
        x, previous, before = y, action, after
        if term or trunc or drop or cut:
            counters["official_terminal"] += int(term)
            counters["official_deadline"] += int(trunc)
            counters["curriculum_drop_cut"] += int(drop)
            counters["curriculum_horizon_cut"] += int(cut)
            counters["complete_success"] += int(info["is_success"])
            counters[f"success_{mode}"] += int(info["is_success"])
            counters[f"placed_{mode}"] += int(info["placed"])
            info = None
        if step >= args.warmup and step % args.update_every == 0:
            counters["critic_updates"] += 1
            actor_turn = counters["critic_updates"] % 2 == 0 and step >= args.warmup + 128
            batch, holder["lifted"] = replay.sample(rng, with_stage=True, expert_fraction=args.expert_fraction)
            audit = {} if actor_turn else None
            q_loss, loss = gradient_update(actor, critic, target, None, opt, batch, None, actor_turn,
                                           q_weight=args.q_weight, preserve=preserve,
                                           q_normalize=args.q_normalize, gradient_audit=audit,
                                           q_gradient_cap=args.q_gradient_cap,
                                           gradient_project=getattr(args, "gradient_project", False))
            if audit:
                gradient_metrics = audit
                gradient_totals.update(samples=1, opposed=int(audit["cosine"] < 0),
                                       projected=int(audit["projected"]),
                                       still_opposed=int(audit["adjusted_dot"] < -1e-7),
                                       cosine=audit["cosine"], adjusted_cosine=audit["adjusted_cosine"],
                                       adjusted_sac_norm=audit["adjusted_sac_norm"],
                                       clipped=int(audit["multiplier"] < 1),
                                       sac_norm=audit["sac_norm"], behavior_norm=audit["behavior_norm"],
                                       q_abs_mean=audit["q_abs_mean"], target_abs_mean=audit["target_abs_mean"],
                                       reward_abs_mean=audit["reward_abs_mean"])
            if loss is not None:
                actor_loss = loss
            counters["actor_updates"] += int(actor_turn)
        if step % args.save_every == 0 or step == args.steps:
            with (args.run_dir/f"policy_sac_{step}.pt").open("xb") as stream:
                torch.save(dict(contract=STUDENT_CONTRACT, history=True, context="transport12",
                                state=network.state_dict()), stream)
            delta = torch.stack([(a-b).detach().square().sum()
                                 for a, b in zip(network.parameters(), initial.parameters(), strict=True)]).sum().sqrt()
            critic_norm = float(torch.stack([p.detach().square().sum() for p in critic.parameters()]).sum().sqrt())
            summary = dict(step=step, **counters, critic_loss=q_loss, actor_loss=actor_loss,
                           gradient_audit=gradient_metrics, gradient_aggregate=dict(gradient_totals),
                           actor_terms=holder.get("terms"), log_std=actor.log_std.detach().tolist(),
                           actor_parameter_delta_l2=float(delta), critic_parameter_norm=critic_norm,
                           shaping_sum={k: float(v) for k, v in shaping_sum.items()},
                           stage_fraction={s: counters[f"stage_{s}"] / counters["environment_reward_steps"]
                                           for s in STAGES},
                           supervision=supervision_error(network, data), memory=process_memory(),
                           replay_rows=replay.size, replay_mib=sum(
                               v.nbytes for v in (replay.contexts, replay.next_contexts, replay.actions,
                                                  replay.rewards, replay.end)) / 2**20)
            save_json(args.run_dir/f"updates_{step}.json", summary)
            reports.append(summary)
            print({k: summary.get(k, 0) for k in ("step", "critic_updates", "actor_updates", "complete_success",
                                                  "actor_parameter_delta_l2", "stage_fraction", "memory")}, flush=True)
            with (args.run_dir/f"state_{step}.pt").open("xb") as stream:
                torch.save(dict(step=step, actor=actor.state_dict(), critic=critic.state_dict(),
                                target=target.state_dict(), optimizers=[o.state_dict() for o in opt],
                                reference_post=references["post"].state_dict(), initial=initial.state_dict(),
                                replay=replay.state(), counters=dict(counters), shaping=dict(shaping_sum),
                                compatibility=compatibility,
                                reports=reports, numpy_rng=rng.bit_generator.state,
                                torch_rng=torch.get_rng_state()), stream)
    if not getattr(args, "skip_curriculum_assessment", False):
        save_json(args.run_dir/"curriculum_final.json", assess(env, network, validation_pool))
    n = replay.size
    with (args.run_dir/"online_replay.npz").open("xb") as stream:
        np.savez_compressed(stream, contexts=replay.contexts[:n], next_contexts=replay.next_contexts[:n],
                            actions=replay.actions[:n], environment_rewards=replay.rewards[:n], endings=replay.end[:n],
                            horizon_cut=replay.cut[:n], lifted=replay.lifted[:n], demonstration=replay.demonstration[:n])
    save_json(args.run_dir/"training.json", dict(
        curriculum=args.curriculum, exposure=weights, checkpoint_sha256=digest(args.student),
        prelift_student_sha256=digest(args.prelift_student), q_weight=args.q_weight,
        q_normalize=args.q_normalize, explore_std=args.explore_std, explore_std_max=args.explore_std_max,
        placement_shaping=args.placement_shaping, keep_weight=args.keep_weight, prelift_weight=args.prelift_weight,
        bc_weight=args.bc_weight, actor_lr=args.actor_lr, update_every=args.update_every,
        horizon=args.horizon, official_horizon=args.official_horizon, hold_limit=args.hold_limit, official_seeds=[args.official_first,
                                                                                       args.official_first+99],
        resume_state=str(args.resume_state) if args.resume_state else None,
        train_starts=[(seed, mode) for seed, mode, _ in train_pool],
        validation_starts=[(seed, mode) for seed, mode, _ in validation_pool],
        supervision=data["report"], demonstration_replay_rows=n_demo, expert_fraction=args.expert_fraction,
        gradient_project=getattr(args, "gradient_project", False),
        demonstration_sources=demo_sources, checkpoints=reports))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("student", "teacher", "calibration", "run-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--anchors", type=Path, nargs="+")
    parser.add_argument("--curriculum", choices=("lift", "mixed", "balanced", "exposure"), required=True)
    parser.add_argument("--baseline-assessment", type=Path)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--save-every", type=int, default=800)
    parser.add_argument("--seed", type=int, default=30370)
    exposure = parser.add_argument_group("exposure curriculum (BC-regularized SAC)")
    exposure.add_argument("--exposure", default="official=.30,lift=.25,preloss=.10,lower=.20,boundary=.15")
    exposure.add_argument("--prelift-student", type=Path, help="Incumbent whose pre-lift actions are preserved")
    exposure.add_argument("--postlift-student", type=Path)
    exposure.add_argument("--hold-student", type=Path)
    exposure.add_argument("--prelift-visits", type=Path, nargs="+", default=[])
    exposure.add_argument("--bc-demos", type=Path, nargs="+", default=[])
    exposure.add_argument("--bc-recovery", type=Path, nargs="+", default=[])
    exposure.add_argument("--placement-shaping", action="store_true")
    exposure.add_argument("--q-weight", type=float, default=1.)
    exposure.add_argument("--q-normalize", action="store_true", help="Divide Q by its batch mean magnitude")
    exposure.add_argument("--q-gradient-cap", type=float, default=0.)
    exposure.add_argument("--gradient-project", action="store_true",
                          help="Remove the SAC gradient component opposing behavior preservation")
    exposure.add_argument("--expert-fraction", type=float, default=0.)
    exposure.add_argument("--explore-std", type=float, default=.16)
    exposure.add_argument("--explore-std-max", type=float, default=math.exp(-1.2))
    exposure.add_argument("--keep-weight", type=float, default=1.)
    exposure.add_argument("--prelift-weight", type=float, default=3.)
    exposure.add_argument("--bc-weight", type=float, default=1.5)
    exposure.add_argument("--actor-lr", type=float, default=3e-5)
    exposure.add_argument("--update-every", type=int, default=2)
    exposure.add_argument("--warmup", type=int, default=256)
    exposure.add_argument("--horizon", type=int, default=200)
    exposure.add_argument("--official-horizon", type=int, default=300)
    exposure.add_argument("--hold-limit", type=int, default=75, help="Training cut this many steps after release")
    exposure.add_argument("--official-first", type=int, default=30800)
    exposure.add_argument("--resume-state", type=Path)
    args = parser.parse_args()
    if args.steps < 384 or args.save_every < 1:
        parser.error("The SAC experiment needs at least 384 online steps")
    if not 0. <= args.expert_fraction < 1. or args.q_gradient_cap < 0.:
        parser.error("Invalid expert fraction or gradient cap")
    if not math.exp(-3.2) <= args.explore_std <= args.explore_std_max:
        parser.error("Invalid exploration bounds")
    if args.curriculum == "exposure":
        if not (args.prelift_student and args.prelift_visits and args.bc_demos and args.bc_recovery):
            parser.error("The exposure curriculum needs pre-lift visits, demonstrations and recovery archives")
        if args.official_first < 22000:
            parser.error("Use development seeds for official training starts")
    elif not args.anchors:
        parser.error("The legacy curricula need --anchors")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.control = None
    control, cal = setup(args)
    network = load_student(args.student).network
    if network.context != "transport12" or not network.history:
        parser.error("The initial actor must use the transport12 student contract")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    if args.curriculum == "exposure":
        data, report = supervision_data(args)
        data["report"] = report
        if args.expert_fraction:
            data["expert_replay"] = successful_replay(args.bc_recovery)
        save_json(args.run_dir/"supervision.json", report)
    else:
        anchors = existing_success_contexts(args.anchors)
    with closing(PairedEnv(policy_config_path=control, calibration=cal)) as env:
        train_pool, validation_pool = make_pool(env, args.sources,
                                                require_feasible_lifts=args.curriculum in ("balanced", "exposure"))
        if args.curriculum == "exposure":
            train_exposure(env, args, network, train_pool, validation_pool, data)
        else:
            train(env, args, network, train_pool, validation_pool, anchors)


if __name__ == "__main__":
    main()
