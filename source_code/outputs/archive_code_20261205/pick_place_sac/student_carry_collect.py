"""Collect actual expert recovery episodes from replayed student states."""

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from .pipeline import control_digest
from .student_carry import carry_markers, replay_starts, reset_start, rollout_trace
from .student_pilot import PairedEnv, digest, save_json, setup
from .student_policy import load_student
from .train_expert import load_expert
from .train_robust_expert import DEVELOPMENT

DIAGNOSTIC_SEEDS = (24902, 24906, 29802, 29806, 30101, 30104, 30108, 30111)


def save_expert(path, data, next_sensor, end_context):
    obs, contexts, actions, reward, term, trunc = zip(*data, strict=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, obs=obs, history=contexts, action=actions, reward=reward,
                            next_obs=[*obs[1:], next_sensor], next_history=[*contexts[1:], end_context],
                            terminated=term, truncated=trunc)


def collect_case(env, student, teacher, seed, spawn, root, diagnostic):
    history, previous = reset_start(env, seed, spawn)
    baseline, rows, records = rollout_trace(env, student.network, teacher, history, previous,
                                             cap=420 if diagnostic else 300)
    markers = carry_markers(rows, baseline["first_loss"])
    prefix = np.asarray([r["action"] for r in rows], dtype=np.float32)
    folder = root / str(seed)
    folder.mkdir()
    with (folder/"prefix.npz").open("xb") as stream:
        np.savez_compressed(stream, action=prefix)
    save_json(folder/"student_trace.json", rows)
    branches = {}
    if markers:
        starts = replay_starts(env, seed, spawn, prefix, set(markers.values()))
        for name, index in markers.items():
            state = starts[index]
            history, previous = state.restore(env)
            np.testing.assert_array_equal(history.append(env.sensor(), previous), records[index][1])
            history, previous = state.restore(env)
            continued, _, continuation = rollout_trace(
                env, student.network, teacher, history, previous,
                cap=min(6, len(rows)-index), full=False)
            np.testing.assert_array_equal([r[2] for r in continuation], prefix[index:index+len(continuation)])
            if len(continuation) > 1:
                np.testing.assert_array_equal([r[1] for r in continuation],
                                              [r[1] for r in records[index:index+len(continuation)]])
            branch = dict(index=index, state=rows[index]["pre"], restored_student=continued, restore_exact=True)
            if diagnostic and name in ("preloss", "lift") and (name == "preloss" or "preloss" not in markers):
                for mode in ("student", "expert_grip", "expert"):
                    history, previous = state.restore(env)
                    branch[mode], detail, _ = rollout_trace(
                        env, student.network, teacher, history, previous, mode=mode, cap=300)
                    save_json(folder/f"{name}_{mode}_trace.json", detail)
            if not diagnostic:
                history, previous = state.restore(env)
                expert, expert_rows, transitions = rollout_trace(
                    env, student.network, teacher, history, previous, mode="expert", cap=360)
                sensor = env.sensor()
                end_context = history.append(sensor, transitions[-1][2])
                branch["expert"] = expert
                save_expert(folder/f"{name}_expert.npz", transitions, sensor, end_context)
                save_json(folder/f"{name}_expert_trace.json", expert_rows)
            branches[name] = branch
    result = dict(seed=seed, spawn=spawn, student=baseline, branches=branches)
    save_json(folder/"result.json", result)
    print(seed, "markers", list(branches), "expert success", sum(
        b.get("expert", {}).get("success", False) for b in branches.values()), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("diagnostic", "collect"))
    for label in ("student", "teacher", "calibration", "run-dir"):
        parser.add_argument(f"--{label}", type=Path, required=True)
    parser.add_argument("--first", type=int, default=30200)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--stratified", action="store_true", help="Supplement wide sampling with difficult near-goal clips")
    args = parser.parse_args()
    if args.first < 22000 or not 0 <= args.shard < args.shards:
        parser.error("Use development seeds and valid shards")
    torch.set_num_threads(1)
    args.control = None
    control, cal = setup(args)
    teacher = load_expert(args.teacher, control_digest(control))
    student = load_student(args.student)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    diagnostic = args.mode == "diagnostic"
    seeds = DIAGNOSTIC_SEEDS if diagnostic else range(args.first, args.first+args.count)
    results = []
    with closing(PairedEnv(policy_config_path=control, calibration=cal)) as env:
        for i, seed in enumerate(seeds):
            if i % args.shards == args.shard:
                spawn = dict(DEVELOPMENT).get(seed) if diagnostic else None
                if not diagnostic and args.stratified:
                    rng = np.random.default_rng(seed)
                    spread = [.014, .022, .55] if i % 3 == 0 else [.020, .037, np.pi]
                    spawn = ([.300, 0., 0.] + rng.uniform(-1, 1, 3) * spread).tolist()
                results.append(collect_case(env, student, teacher, seed, spawn, args.run_dir, diagnostic))
    save_json(args.run_dir/"summary.json", dict(student_sha256=digest(args.student),
                                                teacher_sha256=digest(args.teacher), results=results))


if __name__ == "__main__":
    main()
