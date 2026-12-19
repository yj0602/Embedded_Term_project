"""Supervised student training. The loader exposes only sensor/action histories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .student_pilot import digest, save_json
from .student_policy import CONTEXTS, HistoryBuffer, STUDENT_CONTRACT, StudentNetwork


def encode(obs, applied, episode, history, context="legacy"):
    if not history:
        return obs
    last = None
    previous = np.zeros(6, dtype=np.float32)
    values = []
    for x, a, key in zip(obs, applied, episode, strict=True):
        if key != last:
            buffer = HistoryBuffer(context)
            previous.fill(0)
        values.append(buffer.append(x, previous))
        last, previous = key, a.copy()
    return np.asarray(values)


def dataset(paths, history, context="legacy"):
    samples = []
    for p in paths:
        with np.load(p) as src:
            seeds = src["episode"]
            x = encode(src["obs"], src["applied"], seeds, history, context)
            samples.append((x, src["label"], src["phase"], seeds, src["obs"][:, 30]))
    return [np.concatenate(a) for a in zip(*samples, strict=True)]


def open_hold_rows(labels, phase, episodes):
    """Select expert open commands in the first two seconds after release."""
    released = np.flatnonzero(phase == 7)
    _, first, group = np.unique(episodes[released], return_index=True, return_inverse=True)
    elapsed = released - released[first[group]]
    return released[(elapsed < 50) & (labels[released, -1] > .5)]


def balanced_probabilities(phase, episodes, weights):
    """Give each phase its requested mass and split it evenly among its episodes."""
    pairs, groups, counts = np.unique(np.column_stack((phase, episodes)), axis=0,
                                      return_inverse=True, return_counts=True)
    episode_count = np.bincount(pairs[:, 0], minlength=len(weights))
    p = weights[phase] / (counts[groups] * episode_count[phase])
    return p / p.sum()


def configure_optimizer(model, scope, lr):
    model.requires_grad_(scope == "all")
    if scope == "gripper":
        for param in model.head[-1].requires_grad_(True).parameters():
            param.register_hook(lambda grad: torch.cat((torch.zeros_like(grad[:-1]), grad[-1:])))
    trainable = [param for param in model.parameters() if param.requires_grad]
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=0. if scope == "gripper" else .0001)


def parameter_report(model, optimizer, scope, initial):
    """Record exact optimizer membership and persisted changes by tensor and action."""
    registered = {id(param) for group in optimizer.param_groups for param in group["params"]}
    head = model.head[-1]
    last = {id(head.weight), id(head.bias)}
    rows = {}
    for name, param in model.named_parameters():
        trainable = param.requires_grad
        in_optimizer = id(param) in registered
        expected = scope == "all" or id(param) in last
        if (trainable, in_optimizer) != (expected, expected):
            raise RuntimeError(f"Optimizer scope {scope} does not match {name}")
        change = param.detach() - initial[name]
        active = param.numel() if scope == "all" else param[-1].numel() if expected else 0
        rows[name] = dict(shape=list(param.shape), elements=param.numel(), trainable=trainable,
                          optimizer_registered=in_optimizer, active_elements=active,
                          changed_elements=int(torch.count_nonzero(change)), delta_l2=float(change.norm()),
                          delta_max_abs=float(change.abs().max()))
    weight_delta = head.weight.detach() - initial["head.5.weight"]
    bias_delta = head.bias.detach() - initial["head.5.bias"]
    axes = (weight_delta.square().sum(dim=1) + bias_delta.square()).sqrt().tolist()
    if scope == "gripper" and (any(axes[:5]) or any(row["changed_elements"] for row in rows.values()
                                                   if not row["trainable"])):
        raise RuntimeError("A frozen action or shared parameter changed during gripper-only training")
    return dict(scope=scope, total_elements=sum(r["elements"] for r in rows.values()),
                active_elements=sum(r["active_elements"] for r in rows.values()),
                optimizer_elements=sum(r["elements"] for r in rows.values() if r["optimizer_registered"]),
                optimizer_names=[name for name, r in rows.items() if r["optimizer_registered"]],
                changed_elements=sum(r["changed_elements"] for r in rows.values()),
                output_delta_l2=dict(zip(("x", "y", "z", "roll", "flex", "gripper"), axes, strict=True)),
                parameters=rows)


def preservation_samples(paths, args, *, successful_only=False):
    frames, targets, phases, episodes = [], [], [], []
    for filename in paths:
        with np.load(filename) as archive:
            observations, actions = archive["obs"], archive["applied"]
            seeds, stage = archive["episode"], archive["phase"]
            if successful_only:
                study = json.loads((filename.parent / "summary.json").read_text(encoding="utf-8"))
                if study["student_sha256"] != digest(args.resume):
                    raise ValueError(f"Success replay does not match starting student: {filename}")
                mask = np.isin(seeds, [r["seed"] for r in study["episodes"] if r["is_success"]])
            else:
                mask = stage < 4
            if not np.any(mask):
                continue
            inputs = encode(observations, actions, seeds, args.history, args.context)
            frames.append(inputs[mask])
            targets.append(actions[mask])
            phases.append(stage[mask])
            episodes.append(seeds[mask])
    if not frames:
        raise ValueError("No matching preservation samples")
    x, y, phase, ids = map(np.concatenate, (frames, targets, phases, episodes))
    p = balanced_probabilities(phase, ids, np.ones(8)) if successful_only else None
    return torch.from_numpy(x), torch.from_numpy(y), p, sorted(map(int, np.unique(ids)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", type=Path, required=True)
    parser.add_argument("--correction", nargs="+", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--context", choices=CONTEXTS, default="legacy")
    parser.add_argument("--focus-hold", action="store_true",
                        help="Sample more recovery labels around placement and open hold")
    parser.add_argument("--preserve-early", nargs="+", type=Path,
                        help="Preserve the incumbent's actions on its pre-lift visits")
    parser.add_argument("--preserve-successful-visits", nargs="+", type=Path,
                        help="Replay all stages of successful visits from the resumed student")
    parser.add_argument("--preserve-weight", type=float, default=.85)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--release-visits", nargs="+", type=Path,
                        help="Add a balanced gripper loss on teacher and student post-release states")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--train-scope", choices=("all", "gripper"), default="all")
    scope.add_argument("--gripper-only", dest="train_scope", action="store_const", const="gripper",
                       help="Legacy spelling for --train-scope gripper")
    parser.add_argument("--phase-balanced", action="store_true",
                        help="Balance phase and episode sampling, emphasizing transport and lowering")
    parser.add_argument("--seed", type=int, default=29200)
    parser.add_argument("--updates", type=int, default=3200)
    parser.add_argument("--save-every", type=int, default=1600)
    parser.add_argument("--lr", type=float, default=.00035)
    parser.add_argument("--smooth", type=float, default=0.)
    args = parser.parse_args()
    if args.context != "legacy" and not args.history:
        parser.error("Extended context requires history")
    if (args.train_scope == "gripper" or args.preserve_successful_visits) and not args.resume:
        parser.error("Gripper-only fitting and success preservation require a starting checkpoint")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    x, y, phase, ids, valid = dataset(args.data, args.history, args.context)
    val = ids % 13 == 0
    weight = np.array([1.2, 1.15, 1.4, 1.12, 1., 1., 1.25, .65])
    p = weight[phase] / np.sqrt(np.bincount(phase, minlength=8)[phase])
    p[val] = 0
    p /= p.sum()
    balance_weight = np.array([.7, 1., 1.25, 1.3, 1.7, 2.2, 1.5, 1.])
    if args.phase_balanced:
        p[~val] = balanced_probabilities(phase[~val], ids[~val], balance_weight)
    follow = None
    recovery_distribution = None
    if args.correction:
        data = dataset(args.correction, args.history, args.context)
        follow = data[:2]
        if args.focus_hold:
            labels = data[1]
            recovery_phase = data[2]
            priority = np.select([recovery_phase == 7, recovery_phase == 6,
                                  (recovery_phase >= 4) & (labels[:, -1] < -.6)],
                                 [4., 3., 2.], default=.65)
            recovery_distribution = priority / priority.sum()
        if args.phase_balanced:
            recovery_distribution = balanced_probabilities(data[2], data[3], balance_weight)
    anchors = {}
    if args.preserve_early:
        anchors["early"] = preservation_samples(args.preserve_early, args)
    if args.preserve_successful_visits:
        anchors["success"] = preservation_samples(args.preserve_successful_visits, args, successful_only=True)
    release = []
    if args.release_visits:
        visits = dataset(args.release_visits, args.history, args.context)
        for frames, labels, stages, seeds in ((x, y, phase, ids), visits[:4]):
            selected = open_hold_rows(labels, stages, seeds)
            if frames is x:
                selected = selected[~val[selected]]
            if not len(selected):
                raise ValueError("Expected teacher open actions in each release dataset")
            release_seeds = seeds[selected]
            probabilities = balanced_probabilities(stages[selected], release_seeds, np.ones(8))
            release.append((torch.from_numpy(frames[selected]), torch.from_numpy(labels[selected, -1]),
                            probabilities, sorted(map(int, np.unique(release_seeds)))))
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    model = StudentNetwork(args.history, args.context)
    if args.resume:
        archive = torch.load(args.resume, weights_only=True, map_location="cpu")
        if archive["history"] != args.history or archive["contract"] != STUDENT_CONTRACT:
            raise ValueError("Incompatible student checkpoint")
        model.load_state_dict(archive["state"])
    opt = configure_optimizer(model, args.train_scope, args.lr)
    initial = {name: param.detach().clone() for name, param in model.named_parameters()}
    weights = torch.tensor([2., 2., 2., 1., 1.4, 2.3])
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/"parameters_initial.json", parameter_report(model, opt, args.train_scope, initial))
    with torch.no_grad():
        validation_start = model(x[val]).tanh()
    reports = []
    for step in range(1, args.updates+1):
        idx = rng.choice(len(ids), size=192 if follow is None else 144, p=p)
        inputs, target = x[idx], y[idx]
        if follow is not None:
            extra = (rng.integers(len(follow[0]), size=48) if recovery_distribution is None else
                     rng.choice(len(follow[0]), size=48, p=recovery_distribution))
            inputs = torch.cat((inputs, torch.from_numpy(follow[0][extra])))
            target = torch.cat((target, torch.from_numpy(follow[1][extra])))
        raw = model(inputs)
        predicted = raw.tanh()
        mse = ((predicted-target).square()*weights).mean()
        active = target.abs() < .97
        logit = F.smooth_l1_loss(raw, target.clamp(-.995, .995).atanh(), reduction="none")
        loss = mse + .12 * (logit * active * weights).mean()
        if anchors:
            for anchor_x, anchor_y, probabilities, _ in anchors.values():
                anchor = rng.choice(len(anchor_x), size=80, p=probabilities)
                preserve = (model(anchor_x[anchor]).tanh() - anchor_y[anchor]).square()
                loss += args.preserve_weight / len(anchors) * (preserve * weights).mean()
        if release:
            batch = []
            for frames, labels, probabilities, _ in release:
                indices = rng.choice(len(labels), size=24, p=probabilities)
                batch.append((frames[indices], labels[indices]))
            release_x, release_y = map(torch.cat, zip(*batch, strict=True))
            loss += (model(release_x)[:, -1].tanh() - release_y).square().mean()
        if args.smooth:
            # Penalize only excess arm changes over the teacher transition.
            previous = np.maximum(idx-1, 0)
            same = torch.from_numpy(ids[previous] == ids[idx]).float()
            delta = predicted[:len(idx), :5] - model(x[previous])[:, :5].tanh()
            allowed = (y[idx, :5]-y[previous, :5]).abs() + .025
            loss += args.smooth * (((delta.abs()-allowed).clamp_min(0).square().mean(dim=1))*same).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % args.save_every == 0 or step == args.updates:
            with torch.no_grad():
                validation = model(x[val]).tanh()
                axis_error = (validation-y[val]).abs()
                error = axis_error.mean(dim=1).numpy()
            masks = (valid[val] < .5, valid[val] > .5)
            row = dict(updates=step, loss=loss.item(), validation_mae=float(error.mean()),
                       validation_mae_by_axis=axis_error.mean(dim=0).tolist(),
                       validation_action_delta_from_start=(validation-validation_start).abs().mean(dim=0).tolist(),
                       missing_mae=float(error[masks[0]].mean()) if masks[0].any() else None,
                       visible_mae=float(error[masks[1]].mean()) if masks[1].any() else None)
            with (out/f"policy_{step}.pt").open("xb") as stream:
                torch.save(dict(contract=STUDENT_CONTRACT, history=args.history, context=args.context,
                                state=model.state_dict()), stream)
            audit = parameter_report(model, opt, args.train_scope, initial)
            if args.train_scope == "all" and not all(audit["output_delta_l2"].values()):
                raise RuntimeError("Full-action fitting did not change all six output rows")
            save_json(out/f"parameters_{step}.json", audit)
            reports.append(row)
            print(row, flush=True)
    save_json(out/"metrics.json", dict(episodes=len(np.unique(ids)), rows=len(ids),
              validation_rows=int(val.sum()), correction_rows=len(follow[0]) if follow is not None else 0,
              history=args.history, smooth=args.smooth, seed=args.seed, lr=args.lr,
              context=args.context, focus_hold=args.focus_hold,
              train_scope=args.train_scope, phase_balanced=args.phase_balanced,
              gripper_only=args.train_scope == "gripper",
              release_rows=[len(labels) for _, labels, _, _ in release],
              release_episode_ids=[seed_ids for _, _, _, seed_ids in release],
              release_visits=[str(p) for p in args.release_visits or []],
              preserve_weight=args.preserve_weight,
              preservation={name: dict(rows=len(labels), episode_ids=seeds)
                            for name, (_, labels, _, seeds) in anchors.items()},
              preserve_successful_visits=[str(p) for p in args.preserve_successful_visits or []],
              preserve_early=[str(p) for p in args.preserve_early or []],
              data=[str(p) for p in args.data], correction=[str(p) for p in args.correction or []], checkpoints=reports))


if __name__ == "__main__":
    main()
