"""Demonstrations (no --policy) or DAgger data (--policy, --beta) under real-robot servo conditions drawn per seed
(real_servo.RandomRealServo: sensing lag 150-250 ms, deadband 5-8 ticks, lift sag 0-0.10 rad, each 0 with p 0.25),
action base xyz_reference: command (policy_control_cmd.yaml). Same file format as ref_teacher_20261209/collect.py
and robust_20261210/dagger_collect_robust.py, plus the drawn conditions.
Teacher from REF_TEACHER (default teacher_v11gC). Run from source_code:
  python -B outputs/servolag_20261219/collect_real.py --out DIR --first 47000 --count 300 [--policy P --beta .5]
"""
import argparse
from contextlib import closing
import json
from multiprocessing import Pool
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path.cwd()), str(HERE), str(HERE.parent / "ref_teacher_20261209")]
import numpy as np  # noqa: E402

ARGS = None


def stage(info):
    return 4 if info["placed"] else 3 if info["carried"] else 2 if info["lifted"] else 1 if info["steady_grasp"] else 0


def init(args):
    global ARGS
    ARGS = args


def work(seed):
    import importlib
    import os
    import torch
    from stable_baselines3 import SAC
    from pick_place_sac.sensor36 import CONTRACT, make_env
    from real_servo import RandomRealServo
    torch.set_num_threads(1)
    out = Path(ARGS["out"]) / f"{seed}.npz"
    if out.exists():
        with np.load(out) as d:
            return dict(seed=seed, success=bool(d["success"]), steps=len(d["obs"]), resumed=True)
    ReferenceTeacher = importlib.import_module(os.environ.get("REF_TEACHER", "teacher_v11gC")).ReferenceTeacher
    model = None
    if ARGS["policy"]:
        model = SAC.load(ARGS["policy"], device="cpu")
        assert getattr(model, "sensor36_contract", None) == CONTRACT
    rng = np.random.default_rng(seed)
    env = make_env(HERE / "policy_control_cmd.yaml",
                   Path("policies/sensor36_v11g_sac/calibration.json"))
    randomizer = RandomRealServo(env, np.random.default_rng([seed, 19]))
    with closing(env):
        obs, info = env.reset(seed=seed)
        teacher = ReferenceTeacher(env)
        rows, labels, executed, stages, teacher_steps = [], [], [], [], 0
        while True:
            label = teacher.predict(obs)[0]
            if model is None or rng.random() < ARGS["beta"]:
                action, teacher_steps = label, teacher_steps + 1
            else:
                action = model.predict(obs, deterministic=True)[0]
            rows.append(obs); labels.append(label); executed.append(action)
            obs, _, term, trunc, info = env.step(action)
            stages.append(stage(info))
            if term or trunc:
                break
    np.savez_compressed(out, obs=np.asarray(rows, np.float32).reshape(-1, 36),
                        labels=np.asarray(labels, np.float32).reshape(-1, 6),
                        executed=np.asarray(executed, np.float32).reshape(-1, 6), stages=np.asarray(stages, np.int8),
                        success=bool(info["is_success"]), relabelled=model is not None, conditions=np.asarray(randomizer.last))
    return dict(seed=seed, success=bool(info["is_success"]), steps=len(rows), conditions=list(randomizer.last),
                max_stage=int(max(stages)) if stages else 0, teacher_share=round(teacher_steps / max(len(rows), 1), 3),
                time_s=round(float(env.data.time), 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--policy")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.first < 22000:
        raise ValueError("Development seeds only")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(a.first, a.first + a.count))
    with Pool(a.workers, initializer=init, initargs=(dict(policy=a.policy, out=str(out), beta=a.beta),),
              maxtasksperchild=8) as pool:  # fresh workers: memory grew on long runs (C, desktop)
        rows = []
        for r in pool.imap_unordered(work, seeds):
            rows.append(r)
            if len(rows) % 25 == 0:
                print(len(rows), "done,", sum(x["success"] for x in rows), "successful", flush=True)
    rows.sort(key=lambda r: r["seed"])
    (out / "collect.json").write_text(json.dumps(dict(policy=a.policy, beta=a.beta, episodes=rows), indent=1),
                                      encoding="utf-8")
    print("total", len(rows), "successful", sum(r["success"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
