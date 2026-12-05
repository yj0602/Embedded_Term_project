"""Copy a completed matched experiment into a small simulation-only archive."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import mujoco
import numpy as np

from pick_place_sac.diagnostics import DiagnosticControl
from pick_place_sac.env import ROBOT_JOINTS, PickPlaceEnv
from pick_place_sac.inference import SACInference
from pick_place_sac.pipeline import control_digest, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def copy_policy(source, destination, observation, digest):
    with ZipFile(source) as saved, ZipFile(destination, "w") as copy:
        for entry in saved.infolist():
            payload = saved.read(entry)
            if entry.filename == "data":
                data = json.loads(payload)
                data["tensorboard_log"] = None  # The training machine's absolute path is not part of the policy.
                payload = json.dumps(data).encode()
            copy.writestr(entry, payload)
    trained = SACInference(source)
    archived = SACInference(destination)
    archived.verify_control_profile(digest)
    np.testing.assert_array_equal(trained.predict(observation), archived.predict(observation))
    return sha256(destination.read_bytes()).hexdigest()


def copy_run(source, dest):
    run = read_json(source / "run.json")
    metrics = read_json(source / "metrics.json")
    final = read_json(source / "official" / "evaluation_summary.json")
    episodes = read_csv(source / "official" / "evaluation_episodes.csv")
    if metrics["steps_completed"] != run["steps_requested"] or [int(row["seed"]) for row in episodes] != list(range(10)):
        raise ValueError("Export requires completed training and the ten held-out official episodes")
    dest.mkdir(parents=True, exist_ok=True)
    for file in ("run.json", "sac_config.yaml", "policy_control.yaml", "metrics.json", "best.json",
                 "training_episodes.csv", "validation_history.csv", "observation_example.json"):
        shutil.copyfile(source / file, dest / file)
    shutil.copyfile(source / "official" / "evaluation_episodes.csv", dest / "official_episodes.csv")
    final["policy"] = "policy_best.zip"
    write_json(dest / "official_summary.json", final)
    digest = control_digest(dest / "policy_control.yaml")
    observation = read_json(dest / "observation_example.json")
    policy_hashes = {}
    for name in ("policy_best.zip", "policy_final.zip"):
        policy_hashes[name] = copy_policy(source / name, dest / name, observation, digest)
    write_json(dest / "policy_sha256.json", policy_hashes)
    return run, {**metrics, **final, "best_steps": read_json(dest / "best.json")["timesteps"]}


def transport_samples(source):
    with PickPlaceEnv() as env:
        env.reset(seed=1000)
        control = DiagnosticControl(env)
        state = mujoco.MjData(env.model)
        axes = [env.model.jnt_qposadr[env.model.joint(name).id] for name in ROBOT_JOINTS]
        for path in sorted(source.glob("seed-*-placement.csv")):
            initial = None
            for row in read_csv(path):
                if row["phase"] != "carry":
                    continue
                state.qpos[axes] = [float(row[f"{joint}_rad"]) for joint in ROBOT_JOINTS]
                mujoco.mj_kinematics(env.model, state)
                rotation = env._base_rotation().T @ state.site_xmat[control.eef_site].reshape(3, 3)
                relative = rotation.T @ np.array([float(row[f"cube_{a}_m"]) - float(row[f"eef_{a}_m"]) for a in "xyz"])
                if initial is None:
                    initial = relative
                delta_mm = 1000 * (relative - initial)
                yield {
                    "trial": path.stem.removesuffix("-placement"), "time_s": round(float(row["time_s"]), 6),
                    **{f"relative_d{a}_mm": round(delta, 4) for a, delta in zip("xyz", delta_mm)},
                    "relative_slip_mm": round(np.linalg.norm(delta_mm), 4),
                    **{key: round(float(row[key]), 6) for key in (
                        "fixed_force_n", "moving_force_n", "gripper_cmd_rad", "gripper_actual_rad", "wrist_flex_rad",
                        "wrist_roll_rad", "cube_clearance_m",
                    )},
                    "reason": row["reason"],
                }


def cadence_rates(source):
    for period_ms in (10, 20, 40, 50):
        run = source / f"throughput_{period_ms}ms"
        metrics = read_json(run / "metrics.json")
        yield {"period_ms": period_ms, **metrics}


def cadence_trials(source):
    for summary in read_csv(source / "summary.csv"):
        period_ms = round(float(summary["control_period_s"]) * 1000)
        rows = read_csv(source / f"{period_ms}ms" / "central-actions.csv")
        dt = np.diff([float(row["time_s"]) for row in rows])
        wrist = np.array([[float(row[key]) for key in ("wrist_roll_rad", "wrist_flex_rad")] for row in rows])
        peak_rates = np.max(np.abs(np.diff(wrist, axis=0)) / dt[:, None], axis=0)
        first_loss = next((row for row in rows if int(row["contact_loss_events"]) > 0), None)
        yield {
            **summary, "max_sample_roll_rad_s": float(peak_rates[0]),
            "max_sample_flex_rad_s": float(peak_rates[1]),
            "episode_with_contact_loss": int(first_loss is not None),
            "first_loss_phase": first_loss["phase"] if first_loss else "",
            "first_loss_time_s": first_loss["time_s"] if first_loss else "",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    runs = {}
    summaries = {}
    for mode in ("basic", "shaped"):
        runs[mode], summaries[mode] = copy_run(args.source / f"train_{mode}", args.dest / mode)
    for field in ("seed", "steps_requested", "stages", "controller_config_sha256", "source_sha256"):
        if runs["basic"][field] != runs["shaped"][field]:
            raise ValueError(f"Runs disagree on shared field {field}")
    write_json(args.dest / "comparison.json", summaries)
    write_csv(args.dest / "cadence.csv", list(cadence_trials(args.source / "cadence_equal_rates")))
    shutil.copyfile(args.source / "transport" / "summary.csv", args.dest / "transport.csv")
    write_csv(args.dest / "transport_carry.csv", list(transport_samples(args.source / "transport")))
    write_csv(args.dest / "cadence_learning_rates.csv", list(cadence_rates(args.source)))
    shutil.copyfile(args.source / "pilot" / "metrics.json", args.dest / "pilot_metrics.json")
    shutil.copyfile(args.source / "pilot" / "training_episodes.csv", args.dest / "pilot_episodes.csv")


if __name__ == "__main__":
    main()
