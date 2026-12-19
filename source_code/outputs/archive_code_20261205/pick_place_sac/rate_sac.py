"""Long online SAC under a fixed, provisional rate-limited simulation controller."""

from collections import Counter
from copy import deepcopy
import json

import numpy as np
import torch
from torch.nn import functional as F

from .expert_robust import MILESTONES
from .provisional_sac import evaluate
from .rate_curriculum import RateStart
from .student_carry import reset_start
from .student_policy import STUDENT_CONTRACT
from .student_sac import Actor, Critic, Replay, balanced_start_kind, frame, gradient_update, process_memory


GAMMA = .998
INTERVAL = 5000
MAX_AGE = {"official": 750, "pregrasp": 300, "lift": 375, "place": 325}
KEYS = ("is_success", "placed", "carried", "lifted", "steady_grasp")
GRIPPER_WEIGHTED = torch.tensor([1., 1., 1., 1., 1., 2.])  # same per-dimension weights as the default behavior term


def margin_mm(env):
    _, _, _, corners = env._physical_snapshot()
    return float(1000 * (env.target_side_length_m / 2 - np.abs(corners[:, :2] - env.target_center_xy_m).max()))


def shaping(before, margin, info):
    old_margin, steady, placed, released = before
    state = info["placement"]
    grasp_engaged = min(state["fixed_n"], state["moving_n"]) >= .02
    return {
        "reduce_pregrasp_urgency": -.75 * info["reward_terms"].get("grasp_timing", 0.),
        "steady_grasp": 2. * (info["steady_grasp"] and not steady),
        "carry_footprint_progress": .05 * (np.clip(margin, -100., 6.) - np.clip(old_margin, -100., 6.))
            if info["lifted"] and grasp_engaged and not released else 0.,
        "inside_touchdown": 2. * (info["placed"] and not placed and margin >= 1.),
        "release_outside": -min(3., .6 + .05 * -margin)
            if info["released"] and not released and margin < 0. else 0.,
        "eligible_hold": .035 * (info["held_s"] > 0.),
    }


def counts(rows):
    return {k: sum(bool(row[k]) for row in rows) for k in MILESTONES}


def evaluation_summary(rows):
    failures = Counter()
    seconds = [row["time_s"] for row in rows if row["is_success"]]
    for row in rows:
        if not row["is_success"]:
            failures[next((k for k in ("released", "placed", "carried", "lifted", "steady_grasp",
                                      "aligned", "approach") if row[k]), "no_approach")] += 1
    return dict(n=len(rows), counts=counts(rows), mean_success_time_s=float(np.mean(seconds)) if seconds else None,
                mean_end_time_s=float(np.mean([row["time_s"] for row in rows])),
                failures_by_last_stage=dict(failures), episodes=rows)


def rank(summary):
    return tuple(summary["counts"][key] for key in KEYS)


def evaluate_sets(env, network, original_apply, capped_apply, cases):
    result = {}
    try:
        for label, suite in cases.items():
            env.controller.apply = original_apply if label == "nominal_central" else capped_apply
            rows = [evaluate(env, network, seed, spawn) for seed, spawn in suite]
            result[label] = evaluation_summary(rows)
    finally:
        env.controller.apply = capped_apply
    return result


def should_continue(step, scored, baseline, *, capped_priority=False):
    if step < 20_000:
        return True, "complete_initial_budget"
    latest = scored[-2:]
    if all(row["nominal_central"]["counts"]["is_success"] < 2 for row in latest) and not (
            capped_priority and any(row[group]["counts"]["is_success"]
                                    for row in latest for group in ("capped_central", "capped_random"))):
        return False, "sustained_nominal_central_regression"
    suites = ("capped_random", "capped_central") if capped_priority else ("capped_random",)
    scores = np.array([tuple(value for group in suites for value in rank(row[group])) for row in scored])
    threshold = np.asarray([value for group in suites for value in rank(baseline[group])])
    if not np.any(scores[-2:] > threshold):
        return False, "no_recent_random_stage_improvement"
    if step >= 30_000 and not np.any(scores[-3:].max(axis=0) > scores[:-3].max(axis=0)):
        return False, "no_new_random_milestone_high_in_three_intervals"
    return True, "recent_random_stage_improvement"


SELECTION_STAGES = tuple(reversed(MILESTONES))  # is_success, released, placed, ..., approach


def candidate_score(suites):
    """Rank a checkpoint by full success first, then by the highest stages reached.

    The capped (deployment-like) central and random suites are summed per stage and compared
    lexicographically; ties fall back to the random suite alone, then to the unrestricted central
    suite. A lower stage can never outweigh a higher one.
    """
    def stages(group):
        return np.array([suites[group]["counts"][key] for key in SELECTION_STAGES])
    capped = stages("capped_random") + stages("capped_central")
    return (*capped.tolist(), *stages("capped_random").tolist(), *stages("nominal_central").tolist())


def numpy_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported report type {type(value).__name__}")


class RateGuide:
    """Supervised labels from verified capped episodes, kept separate from Replay."""

    def __init__(self, paths, seed=33820):
        frames, actions, phases = [], [], []
        for path in paths:
            with np.load(path) as data:
                frames.append(data["contexts"])
                actions.append(data["actions"])
                phases.append(data["phases"])
        self.frames = torch.from_numpy(np.concatenate(frames))
        self.actions = torch.from_numpy(np.concatenate(actions))
        phase = np.concatenate(phases)
        self.classes = [np.flatnonzero(phase == label) for label in range(5)]
        if any(not len(rows) for rows in self.classes):
            raise ValueError("Guidance must include all physical task phases")
        self.rng = np.random.default_rng(seed)
        self.weights = torch.tensor([1.8, 1.8, 1.8, 1., 1.4, 2.3])

    def loss(self, network):
        indices = np.concatenate([self.rng.choice(rows, size=12) for rows in self.classes])
        y = self.actions[indices]
        raw = network(self.frames[indices])
        return ((raw.tanh() - y).square() * self.weights).mean() + .06 * F.smooth_l1_loss(
            raw, y.clamp(-.995, .995).atanh())

    def prefit(self, network, reference, anchors, steps=450):
        optimizer = torch.optim.Adam(network.parameters(), lr=2e-4)
        for _ in range(steps):
            selected = anchors[self.rng.integers(len(anchors), size=24)]
            with torch.no_grad():
                old = reference(selected).tanh()
            loss = self.loss(network) + .5 * (network(selected).tanh() - old).square().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.)
            optimizer.step()
        return float(loss.detach())


def train(env, network, pool, anchors, directory, original_apply, capped_apply, cases, baseline,
          *, maximum=50_000, seed=32720, resume=None, guide=None, prefit=True, interval=INTERVAL,
          actor_lr=3e-5, actor_start=512, start_weights=None, preserve_replay=False, stop_rule=None):
    """Online SAC with optional supervised guidance.

    Defaults reproduce the earlier runs. `preserve_replay` keeps the actor close to the frozen starting
    policy on the sampled Replay states as well as on the guidance set; the earlier guided objective
    constrained only guidance and anchor states. `actor_start` delays actor updates so that the critic
    learns first from the frozen policy's own transitions. `prefit=False` starts from `network` as is.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    reference = deepcopy(network).requires_grad_(False)
    if guide is not None and prefit:
        loss = guide.prefit(network, reference, anchors)
        with (directory / "policy_supervised_init.pt").open("xb") as stream:
            torch.save(dict(contract=STUDENT_CONTRACT, history=True, context="transport12",
                            state=network.state_dict()), stream)
        print("supervised initial", 450, loss, flush=True)
    actor = Actor(network, std=.10, std_max=.14)
    critic = Critic()
    target = deepcopy(critic).requires_grad_(False)
    opt = (torch.optim.Adam(actor.parameters(), lr=actor_lr), torch.optim.Adam(critic.parameters(), lr=3e-4))
    replay = Replay(maximum)
    train_counts, reward_totals = Counter(), Counter()
    order = {mode: rng.permutation(len(starts)) for mode, starts in pool.items()}
    cursors = Counter()
    available = [(0, mode, None) for mode in pool]
    finished, evaluated = [], []
    episode = None
    best = None
    start_step = 0
    if resume:
        start_step = resume["step"]
        saved = torch.load(directory / f"sac_state_{start_step}.pt", weights_only=False, map_location="cpu")
        if saved["gamma"] != GAMMA or saved["step"] != start_step or start_step >= maximum:
            raise ValueError("Resume state does not match the online run")
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        target.load_state_dict(saved["target"])
        for optimizer, state in zip(opt, saved["optimizer"], strict=True):
            optimizer.load_state_dict(state)
        for end in range(interval, start_step + 1, interval):
            with np.load(directory / f"fresh_replay_{end}.npz") as chunk:
                for name in ("contexts", "next_contexts", "actions", "rewards", "end", "cut", "lifted"):
                    getattr(replay, name)[end - interval:end] = chunk[name]
        replay.index = replay.size = start_step
        train_counts.update(resume["training"])
        cursors.update({mode: train_counts[f"episodes_{mode}"] for mode in MAX_AGE})
        cursors.update([resume["interrupted_curriculum_mode"]])
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        evaluated.append(resume["reports"])
        best = (candidate_score(evaluated[0]), start_step)
    for step in range(start_step + 1, maximum + 1):
        if episode is None:
            weights = start_weights or ({"official": .40, "pregrasp": .28, "lift": .20, "place": .12} if step <= 5000
                                        else {"official": .52, "pregrasp": .20, "lift": .16, "place": .12})
            mode = balanced_start_kind(train_counts, available, weights)
            if mode == "official":
                ident = 33100 + cursors[mode]
                history, previous = reset_start(env, ident)
                assert env.tracker.initial_clean
                np.testing.assert_array_equal(env.controller.joint_positions(), env._ready_qpos)
            else:
                if cursors[mode] and cursors[mode] % len(pool[mode]) == 0:
                    order[mode] = rng.permutation(len(pool[mode]))
                ident, bookmark = pool[mode][order[mode][cursors[mode] % len(pool[mode])]]
                history, previous = bookmark.restore(env)
            cursors[mode] += 1
            x = frame(env, history, previous)
            age = 0
            old_margin = margin_mm(env)
            episode = dict(mode=mode, seed=ident, step=step, initial_lift=env.tracker.lifted,
                           start_time_s=float(env.data.time), stage_hits=dict.fromkeys(KEYS, False))
        with torch.no_grad():
            action = actor.sample(torch.from_numpy(x[None]))[0][0].numpy().copy()
        before = (old_margin, env._steady_grasp, env.tracker.placed, env._released)
        was_lifted = env.tracker.lifted
        _, reward, term, trunc, info = env.step(action)
        old_margin = margin_mm(env)
        bonus = shaping(before, old_margin, info)
        reward += sum(bonus.values())
        y = frame(env, history, action)
        age += 1
        cut = mode != "official" and age >= MAX_AGE[mode] and not (term or trunc)
        replay.add(x, action, reward, y, (term, trunc, False), cut=cut, lifted=was_lifted)
        x, previous = y, action
        reward_totals.update(info["reward_terms"])
        reward_totals.update(bonus)
        train_counts[f"step_{mode}"] += 1
        for key in KEYS:
            episode["stage_hits"][key] |= bool(info[key])
        if term or trunc or cut:
            finished.append(dict(**episode, decisions=age, end_time_s=float(env.data.time),
                                 end_reason=info["end_reason"] or "curriculum_cut_bootstrap",
                                 longest_hold_s=env.tracker.longest_hold_s, margin_mm=old_margin))
            train_counts[f"episodes_{mode}"] += 1
            train_counts[f"success_{mode}"] += int(info["is_success"])
            episode = None
        if step >= 384 and step % 4 == 0:
            train_counts["critic_updates"] += 1
            update_actor = step >= actor_start and train_counts["critic_updates"] % 2 == 0
            batch = replay.sample(rng, batch=64)
            selected = anchors[rng.integers(len(anchors), size=40)]
            preserve = None
            if guide is not None and preserve_replay:
                def preserve(current, states):
                    # Replay states the current policy actually visits, plus the guidance set.
                    with torch.no_grad():
                        old = reference(states).tanh()
                    drift = ((current(states).tanh() - old).square() * GRIPPER_WEIGHTED).mean()
                    return 1.8 * guide.loss(current) + 4. * drift
            elif guide is not None:
                def preserve(current, _):
                    with torch.no_grad():
                        old = reference(selected).tanh()
                    return 1.8 * guide.loss(current) + (current(selected).tanh() - old).square().mean()
            gradient_update(actor, critic, target, reference, opt, batch, selected, update_actor,
                            q_weight=.45 if guide else .65, q_normalize=True, gamma=GAMMA, preserve=preserve)
            train_counts["actor_updates"] += int(update_actor)
        if step % 1000 == 0:
            print("train", step, dict(train_counts), flush=True)
        if step % interval:
            continue
        with (directory / f"policy_sac_{step}.pt").open("xb") as stream:
            torch.save(dict(contract=STUDENT_CONTRACT, history=True, context="transport12",
                            state=network.state_dict()), stream)
        with (directory / f"sac_state_{step}.pt").open("xb") as stream:
            torch.save(dict(step=step, gamma=GAMMA, actor=actor.state_dict(), critic=critic.state_dict(),
                            target=target.state_dict(), optimizer=[optimizer.state_dict() for optimizer in opt],
                            torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state), stream)
        with (directory / f"fresh_replay_{step}.npz").open("xb") as stream:
            start = step - interval
            np.savez_compressed(stream, contexts=replay.contexts[start:step], next_contexts=replay.next_contexts[start:step],
                                actions=replay.actions[start:step], rewards=replay.rewards[start:step],
                                end=replay.end[start:step], cut=replay.cut[start:step], lifted=replay.lifted[start:step])
        bookmark = RateStart.capture(env, history, previous) if episode is not None else None
        by_suite = evaluate_sets(env, network, original_apply, capped_apply, cases)
        if bookmark:
            history, previous = bookmark.restore(env)
        evaluated.append(by_suite)
        score = candidate_score(by_suite)
        if best is None or score > best[0]:
            best = (score, step)
        proceed, reason = (stop_rule(step, evaluated, baseline) if stop_rule is not None
                           else should_continue(step, evaluated, baseline, capped_priority=guide is not None))
        delta = sum(float((p - q).detach().square().sum()) for p, q in
                    zip(network.parameters(), reference.parameters(), strict=True)) ** .5
        metadata = dict(step=step, training=dict(train_counts), gamma=GAMMA, reports=by_suite,
                        completed_training_episodes=finished, active_training_episode=episode,
                        prior_interrupted_step=start_step or None,
                        cumulative_rewards={k: float(v) for k, v in reward_totals.items()},
                        student_weight_change=delta, best_development_step=best[1],
                        continue_training=proceed and step < maximum,
                        decision=reason if step < maximum or not proceed else "budget_complete", memory=process_memory())
        serialized = json.dumps(metadata, indent=2, allow_nan=False, default=numpy_scalar)
        with (directory / f"progress_{step}.json").open("x", encoding="utf-8") as stream:
            stream.write(serialized)
        print("evaluate", step, {key: value["counts"] for key, value in by_suite.items()}, metadata["decision"], flush=True)
        if not metadata["continue_training"]:
            break
    return metadata
