"""Collect verified expert demos, clone the Sensor36 actor, and evaluate frozen policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from stable_baselines3 import SAC

from .compare_sensor36_lift import LiftProbe, SEEDS, aggregate
from .expert_robust import clone_loss
from .expert_transport import BUNDLE, CONDITIONS, TransportExpert, make_simulation
from .pilot_expert_demos import replay
from .policy_adapter import file_sha256
from .sensor36 import CONTRACT, new_model, relabel


TRAIN_SEED_START = 50000
TRAIN_SEED_STOP = 55000
QUOTAS = {False: 134, True: 175}
BC_UPDATES = 4000
BC_BATCH = 256
BC_LR = 1e-4


def worker_init(condition):
    global simulation, expert_condition
    simulation = make_simulation()
    expert_condition = condition


def run_demo(case):
    seed, perturbed = case
    expert = TransportExpert(simulation, seed, perturbed, expert_condition)
    expert.run()
    result = expert.summary()
    if not result["is_success"]:
        return result, None
    replay_success, max_error = replay(simulation, expert)
    result.update(replay_success=replay_success, replay_max_sensor36_error=max_error)
    if not replay_success or max_error != 0.:
        raise RuntimeError(f"Expert replay mismatch for {seed}, perturbed={perturbed}")
    raw = np.asarray(expert.labels, dtype=np.float32)
    obs = np.asarray(expert.observations, dtype=np.float32)
    executed = np.asarray(expert.actions, dtype=np.float32)
    corrected = relabel(raw)
    n = len(obs)
    if obs.shape != (n, 36) or raw.shape != (n, 6) or not np.isfinite(obs).all() or not np.isfinite(corrected).all():
        raise RuntimeError(f"Invalid demo data for {seed}, perturbed={perturbed}")
    if perturbed and (not result["perturb_executed"] or not np.any(raw != executed)):
        raise RuntimeError(f"Missing executed perturbation or correction labels for {seed}")
    return result, dict(obs36=obs, executed=executed, raw_labels=raw, labels=corrected)


def record_settings(out, **details):
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(command=sys.orig_argv,
                    bundle_sha256={name: file_sha256(BUNDLE / name)
                                   for name in ("policy.zip", "policy_control.yaml", "calibration.json")},
                    **details)
    (out / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def collect(args):
    record_settings(args.out, condition=args.condition, clean_quota=QUOTAS[False], perturbed_quota=QUOTAS[True],
                    seed_range=[TRAIN_SEED_START, TRAIN_SEED_STOP - 1])
    count = {key: 0 for key in QUOTAS}
    accepted = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init, initargs=(args.condition,)) as workers, (
        args.out / "attempts.jsonl"
    ).open("x", encoding="utf-8") as log:
        for start in range(TRAIN_SEED_START, TRAIN_SEED_STOP, 12):
            cases = [(seed, kind) for seed in range(start, min(start + 12, TRAIN_SEED_STOP))
                     for kind in QUOTAS if count[kind] < QUOTAS[kind]]
            for result, trajectory in workers.map(run_demo, cases):
                kind = result["perturbed"]
                if trajectory is not None and count[kind] < QUOTAS[kind]:
                    name = f"trajectory_{result['seed']}_{int(kind)}.npz"
                    with (args.out / name).open("xb") as out:
                        np.savez_compressed(out, **trajectory)
                    result.update(file=name, rows=len(trajectory["obs36"]))
                    count[kind] += 1
                    accepted.append(result)
                log.write(json.dumps(result, allow_nan=False) + "\n")
            log.flush()
            print(f"through seed {min(start + 11, TRAIN_SEED_STOP - 1)}: {count[False]}/134 clean, {count[True]}/175 perturbed", flush=True)
            if count == QUOTAS:
                break
    with (args.out / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump({"completed": count == QUOTAS, "episodes": accepted}, stream, indent=2, allow_nan=False)
    if count != QUOTAS:
        raise RuntimeError(f"Seed range exhausted with counts {count}")


def load_training(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    records = manifest["episodes"]
    if not manifest["completed"] or any(sum(r["perturbed"] == k for r in records) != q for k, q in QUOTAS.items()):
        raise ValueError("Expected 134 clean and 175 perturbed trajectories")
    if not all(r["replay_success"] and r["replay_max_sensor36_error"] == 0. for r in records):
        raise ValueError("Expected every trajectory to pass exact replay")
    seeds = sorted({r["seed"] for r in records})
    rng = np.random.default_rng(0)
    validation_seeds = set(int(s) for s in rng.choice(seeds, len(seeds) // 10, replace=False))
    groups = {False: [], True: []}
    for row in records:
        with np.load(path / row["file"]) as file:
            groups[row["seed"] in validation_seeds].append((file["obs36"], file["labels"]))
    tensors = [tuple(torch.from_numpy(np.concatenate(values)) for values in zip(*groups[key])) for key in (False, True)]
    return tensors, sorted(validation_seeds)


def train(args):
    ((train_obs, train_labels), (val_obs, val_labels)), validation_seeds = load_training(args.data)
    record_settings(args.out, seed=0, validation_seeds=validation_seeds, data_dir=str(args.data),
                    actor=[128, 128], activation="ReLU", learning_rate=BC_LR,
                    batch_size=BC_BATCH, updates=BC_UPDATES, train_rows=len(train_obs), val_rows=len(val_obs),
                    loss="expert_robust.clone_loss")
    rng = torch.Generator().manual_seed(0)
    with closing(make_simulation()) as env, (args.out / "loss.csv").open("x", encoding="utf-8", newline="") as stream:
        model = new_model(env, seed=0, learning_rate=BC_LR, batch_size=BC_BATCH)
        optimizer = model.actor.optimizer
        writer = csv.writer(stream)
        writer.writerow(("updates", "validation_clone_loss", "validation_mae"))
        for update in range(BC_UPDATES + 1):
            if update % 500 == 0:
                with torch.no_grad():
                    val_loss = float(clone_loss(model.actor, val_obs, val_labels))
                    val_mae = float((model.actor(val_obs, deterministic=True) - val_labels).abs().mean())
                writer.writerow((update, val_loss, val_mae))
                stream.flush()
                print(update, val_loss, val_mae, flush=True)
            if update == BC_UPDATES:
                break
            batch = torch.randint(len(train_obs), (BC_BATCH,), generator=rng)
            optimizer.zero_grad()
            clone_loss(model.actor, train_obs[batch], train_labels[batch]).backward()
            optimizer.step()
        model.save(args.out / "policy_bc_4000.zip")


def evaluate(args):
    model = SAC.load(args.policy, device="cpu")
    if getattr(model, "sensor36_contract", None) != CONTRACT:
        raise ValueError("Expected a Sensor36 checkpoint")
    record_settings(args.out, policy=str(args.policy), policy_sha256=file_sha256(args.policy), seeds=list(SEEDS))
    with closing(make_simulation()) as env, (args.out / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        probe = LiftProbe(env)
        results = []
        for seed in SEEDS:
            row = probe.run(model, seed)
            results.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(seed, row["first_unmet"] or "success", flush=True)
    (args.out / "summary.json").write_text(json.dumps(aggregate(results), indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    collection = modes.add_parser("collect")
    collection.add_argument("--condition", choices=CONDITIONS, required=True)
    collection.add_argument("--workers", type=int, default=4)
    training = modes.add_parser("train")
    training.add_argument("--data", type=Path, required=True)
    evaluation = modes.add_parser("evaluate")
    evaluation.add_argument("--policy", type=Path, required=True)
    for mode in (collection, training, evaluation):
        mode.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    {"collect": collect, "train": train, "evaluate": evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
