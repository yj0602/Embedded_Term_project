"""Paired observations and closed-loop evaluation for a simulation-only student pilot."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from .expert_env import ExpertPickPlaceEnv
from .expert_robust import MILESTONES
from .observation import TopMaskDetector
from .pipeline import control_digest
from .policy_env import PolicyPickPlaceEnv
from .train_expert import load_expert
from .train_robust_expert import DEVELOPMENT, FRESH_HOLDOUT, HOLDOUT, HOME


PHASES = ("approach", "align", "grasp", "lift", "carry", "lower", "release", "hold")


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


class AuditedDetector(TopMaskDetector):
    """Measure failures of the existing detector without altering its output."""

    def detect(self):
        self.hits = []
        result = super().detect()
        reason, blocker = "", ""
        if result is None:
            reason = ("coarse_hits" if len(self.hits) == 1 else
                      "fine_hits" if self.hits[-1] < self.min_hits else "mask_shape")
            env = self.env
            origin = env.data.cam_xpos[self.camera_id]
            delta = env.data.geom_xpos[self.object_id] - origin
            hit = np.zeros(1, dtype=np.int32)
            mujoco.mj_ray(env.model, env.data, origin, delta / np.linalg.norm(delta),
                          self.visible_groups, True, -1, hit)
            if hit[0] >= 0:
                geom = env.model.geom(int(hit[0]))
                blocker = geom.name or env.model.body(int(geom.bodyid[0])).name
        self.events.append((self.env.data.time, result is not None, reason, blocker))
        return result

    def _mask(self, uv, origin, rotation):
        out = super()._mask(uv, origin, rotation)
        self.hits.append(len(out))
        return out


class PairedEnv(ExpertPickPlaceEnv):
    """The same physics and reward, with a second observation read in the same state."""

    def __init__(self, *, audit=False, **kwargs):
        super().__init__(**kwargs)
        cls = AuditedDetector if audit else TopMaskDetector
        self.detector = cls(self, self.controller.config["observation"])
        self.detector.events = []
        self.on_substep = None

    def sensor(self):
        return PolicyPickPlaceEnv._observe(self)

    def _advance_ticks(self, ticks):
        deadline = super()._advance_ticks(ticks)
        if self.on_substep is not None:
            self.on_substep()
        return deadline


def next_phase(info):
    for index, name in ((7, "released"), (6, "placed"), (5, "carried"), (4, "lifted"),
                        (3, "steady_grasp"), (2, "grasped"), (1, "aligned")):
        if info.get(name):
            return index
    return 0


def train_cases(first, count):
    for i in range(count):
        seed = first + i
        rng = np.random.default_rng(seed + 3)
        if i % 5 == 0:
            spawn = [.300 + rng.uniform(-.011, .011), rng.uniform(-.017, .017), rng.uniform(-.37, .37)]
        elif i % 5 == 1:
            spawn = [rng.uniform(.274, .328), rng.choice([-1, 1]) * rng.uniform(.018, .059),
                     rng.choice([-1, 1]) * rng.uniform(.48, .78) + rng.integers(-1, 2) * np.pi/2]
        else:
            spawn = None
        yield seed, spawn


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def setup(args):
    control = args.control or args.teacher.parent / "policy_control.yaml"
    cal = json.loads(args.calibration.read_text(encoding="utf-8"))
    cal["transport_shaping"] = True
    return control, cal


def run_case(env, teacher, seed, spawn, *, student=None, cap=750, frame=None, collect=True):
    expert, initial = env.reset(seed=seed, options={"diagnostic_spawn": spawn})
    assert not initial["cube_other_contacts"]
    np.testing.assert_array_equal(env.controller.joint_positions(), env._ready_qpos)
    if student:
        student.reset()
    env.detector.events.clear()
    phase = 0
    records = []
    flags = dict.fromkeys(MILESTONES, False)
    last = initial
    if frame:
        frame(env, last, "ready", False)
    for _ in range(cap):
        sensor = env.sensor()
        label, _ = teacher.predict(expert, deterministic=True)
        action = label if student is None else student.predict(sensor)
        if collect:
            rows = (sensor, expert, label, action, phase)
            records.append(rows)
        expert, _, term, trunc, last = env.step(action)
        tcp, _, _, _, lateral = env._geometry()
        for k in flags:
            flags[k] |= bool(last[k]) if k != "approach" else bool(
                np.linalg.norm(lateral) <= .025 and tcp[2] >= env.surface_z_m + .010)
        phase = next_phase(last)
        if frame:
            frame(env, last, PHASES[phase], term or trunc)
        if term or trunc:
            break
    return dict(seed=seed, spawn=initial["initial_spawn"], **flags, time_s=float(last["physics_time_s"]),
                outcome=last["end_reason"] or "pilot_collection_limit",
                hold_s=float(env.tracker.longest_hold_s)), records


def collect(args, env, teacher, out):
    from .student_policy import load_student

    student = load_student(args.student) if args.student else None
    all_rows, report = [], []
    for index, (seed, spawn) in enumerate(train_cases(args.first, args.count)):
        if index % args.shards != args.shard:
            continue
        row, frames = run_case(env, teacher, seed, spawn, student=student, cap=args.cap)
        all_rows.extend((seed, *frame) for frame in frames)
        report.append(row)
        print(seed, row["is_success"], row["time_s"], len(frames), flush=True)
    keys = ("episode", "obs", "expert", "label", "applied", "phase")
    with (out/"paired.npz").open("xb") as stream:
        np.savez_compressed(stream, **{k: np.asarray(v) for k, v in zip(keys, zip(*all_rows), strict=True)})
    save_json(out/"episodes.json", dict(teacher_sha256=digest(args.teacher), episodes=report))


def cases(args):
    hard = json.loads(args.hard.read_text(encoding="utf-8"))["episodes"] if args.hard else []
    return {
        "central": HOME, "development": DEVELOPMENT,
        "difficult": [(x["seed"], x["spawn"]) for x in hard], "holdout": HOLDOUT,
        "extra": FRESH_HOLDOUT, "regression288": [(s, None) for s in range(28800, 28830)],
    }


def eval_models(args, env, teacher, out):
    from .student_policy import load_student

    student = load_student(args.student) if args.student else None
    splits = cases(args)
    for split in args.splits:
        episodes, errors = [], [[] for _ in range(8)]
        for seed, spawn in splits[split]:
            row, frames = run_case(env, teacher, seed, spawn, student=student)
            for sensed, _, label, action, phase in frames:
                errors[phase].append((float(sensed[30]), float(np.mean(np.abs(label-action)))))
            episodes.append(row)
            print(split, seed, row["is_success"], row["time_s"], flush=True)
        by_phase = {}
        for phase, rows in zip(PHASES, errors, strict=True):
            by_phase[phase] = {}
            for valid in (0, 1):
                data = [row[1] for row in rows if row[0] == valid]
                by_phase[phase][str(valid)] = dict(n=len(data), mae=float(np.mean(data)) if data else None)
        save_json(out/f"{split}.json", dict(episodes=episodes, errors=by_phase,
                  counts={k: sum(r[k] for r in episodes) for k in MILESTONES}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "eval"))
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--first", type=int, default=29100)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--cap", type=int, default=750)
    parser.add_argument("--hard", type=Path)
    parser.add_argument("--splits", nargs="+", default=["central", "development", "difficult"])
    args = parser.parse_args()
    if args.first < 22000 or not 0 <= args.shard < args.shards or args.count < args.shards:
        parser.error("Use development seeds and a nonempty shard")
    torch.set_num_threads(1)
    control, cal = setup(args)
    teacher = load_expert(args.teacher, control_digest(control))
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/"settings.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    with closing(PairedEnv(policy_config_path=control, calibration=cal)) as env:
        if args.mode == "collect":
            collect(args, env, teacher, out)
        else:
            eval_models(args, env, teacher, out)


if __name__ == "__main__":
    main()
