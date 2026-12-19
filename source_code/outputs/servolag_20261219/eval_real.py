"""Deterministic evaluation of sensor36 policies or reference teachers under real-robot servo conditions
(real_servo.py: sensing lag, deadband, lift sag): central 3 + dev 30. Condition "dead_time_s:deadband_ticks:const_lift_sag_rad[:response_scale[:gravity_sag_scale]]";
"0:0:0" = the env as trained. Adds the largest |wrist roll| reached before any grasp.
Run from source_code:
  python -B outputs/servolag_20261219/eval_real.py AGENT [...] --control YAML --conds 0:0:0 0.2:6:0.09 --out FILE
  (AGENT: a policy zip or teacher:MODULE)
"""
import argparse
import importlib
import json
from multiprocessing import Pool
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ref_teacher_20261209"))

CONTROL = None
CALIBRATION = Path("policies/sensor36_v11g_sac/calibration.json")


class RollWatch:
    def __init__(self, inner, env):
        self.inner, self.env, self.max_roll, self.grasped = inner, env, 0.0, False

    def predict(self, obs, deterministic=True):
        if self.env.tracker is not None and self.env.tracker.grasped:
            self.grasped = True
        if not self.grasped:
            self.max_roll = max(self.max_roll, abs(float(self.env.controller.joint_positions()[4])))
        return self.inner.predict(obs, deterministic=deterministic)


def work(job):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import SAC
    from pick_place_sac.sensor36 import CONTRACT, make_env, rollout
    from real_servo import RealServo
    name, cond, split, seed, spawn, control = job
    env = make_env(Path(control), CALIBRATION)
    lag, band, sag, resp, gsag = ([float(v) for v in cond.split(":")] + [0.0, 0.0])[:5]
    if lag or band or sag or resp or gsag:            # lag:deadband:const sag[:response scale[:gravity sag scale]]
        RealServo(env).set(lag, int(band), sag, resp, gsag)
    try:
        if name.startswith("teacher:"):
            agent = importlib.import_module(name.split(":", 1)[1]).ReferenceTeacher(env)
        else:
            agent = SAC.load(name, device="cpu")
            assert getattr(agent, "sensor36_contract", None) == CONTRACT
        watch = RollWatch(agent, env)
        row = rollout(watch, env, seed, spawn)
        row["max_roll_before_grasp_rad"] = round(watch.max_roll, 3)
        return name, cond, split, row
    finally:
        env.close()


def main():
    from pick_place_sac.sensor36 import summarize
    from pick_place_sac.train_robust_expert import HOME
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--conds", nargs="+", default=["0:0:0", "0.2:6:0.09"])
    ap.add_argument("--control", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dev-start", type=int, default=36000)
    ap.add_argument("--dev-count", type=int, default=30)
    ap.add_argument("--no-central", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.dev_start < 22000:
        raise ValueError("Development seeds only")
    cases = [] if a.no_central else [("central", s, list(map(float, sp))) for s, sp in HOME]
    cases += [("dev", s, None) for s in range(a.dev_start, a.dev_start + a.dev_count)]
    jobs = [(n, c, split, s, sp, a.control) for n in a.agents for c in a.conds for split, s, sp in cases]
    with Pool(a.workers, maxtasksperchild=8) as pool:  # fresh workers: memory grew on long runs (C, desktop)
        results = pool.map(work, jobs, chunksize=1)
    report = {}
    for n in a.agents:
        for lag in a.conds:
            entry = {}
            for split in ("central", "dev"):
                rows = [r for nn, ll, ss, r in results if nn == n and ll == lag and ss == split]
                if rows:
                    rolls = sorted(r["max_roll_before_grasp_rad"] for r in rows)
                    entry[split] = dict(summary=summarize(rows), median_max_roll=rolls[len(rolls) // 2],
                                        episodes=rows)
            report.setdefault(n, {})[lag] = entry
            line = " | ".join(f"{sp} {e['summary']['stages']} roll_med {e['median_max_roll']}" for sp, e in entry.items())
            print(f"{n} | {lag} | {line}", flush=True)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(dict(dev_start=a.dev_start, conds=a.conds, control=a.control, report=report), f, indent=2)


if __name__ == "__main__":
    main()
