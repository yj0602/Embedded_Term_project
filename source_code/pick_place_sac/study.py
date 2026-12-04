"""Run matched-rate cadence replays and one-factor physical transport trials."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path

import numpy as np

from .diagnose_grasp import TRIALS, write_csv
from .diagnose_place import PlaceDiagnostic, carry_waypoints, seeded_trial
from .diagnose_policy_task import FAILED_SEEDS, replay
from .env import PickPlaceEnv


PERIODS = (0.010, 0.020, 0.040, 0.050)
VARIANTS = ("legacy", "depth", "wrist", "grip", "trapezoid", "slower", "less_acceleration")


class TransportStudy(PlaceDiagnostic):
    def __init__(self, env, folder, variant):
        super().__init__(env, folder)
        self.variant = variant
        if variant == "grip":
            self.carry_grip_rad = 0.065

    def carry_targets(self, y, roll):
        for xyz, (flex, angle) in carry_waypoints(y, roll):
            yield xyz, (min(1.658, flex + 0.05) if self.variant == "wrist" else flex, angle)

    def motion_fractions(self, duration):
        if self.phase != "carry" or self.variant not in ("trapezoid", "slower", "less_acceleration"):
            return super().motion_fractions(duration)
        # Fraction / s and fraction / s². Slower preserves acceleration and
        # less_acceleration preserves peak speed relative to the trapezoid.
        v = (0.7 if self.variant == "slower" else 1.0) * 1.5 / duration
        accel = (0.5 if self.variant == "less_acceleration" else 1.0) * (1.5 / duration) / 0.35
        ramp = v / accel
        end = 1 / v + ramp
        times = np.minimum(np.arange(1, np.ceil(end / 0.01) + 1) * 0.01, end)
        return np.where(times < ramp, 0.5 * accel * times ** 2,
                        np.where(times > end - ramp, 1 - 0.5 * accel * (end - times) ** 2,
                                 v * (times - ramp / 2)))


def transport(folder, seeds):
    rows = []
    with PickPlaceEnv() as env:
        for seed in seeds:
            base = seeded_trial(env, seed)
            for variant in VARIANTS:
                probe = TransportStudy(env, folder, variant)
                trial = replace(base, name=f"seed-{seed}-{variant}",
                                grasp_offset_m=base.grasp_offset_m + (0.002 if variant == "depth" else 0.0))
                with redirect_stdout(io.StringIO()):
                    row = probe.execute(trial, seed)
                carry = [sample for sample in probe.rows if sample["phase"] == "carry"]
                if len(carry) > 2:
                    xyz = np.array([[r[f"eef_{ax}_m"] for ax in "xyz"] for r in carry])
                    dt = np.diff([r["time_s"] for r in carry])
                    velocities = np.diff(xyz, axis=0) / np.maximum(dt[:, None], 1e-9)
                    # Short terminal samples distort finite-difference derivatives.
                    peak_speed = float(np.max(np.linalg.norm(velocities[dt >= 0.018], axis=1), initial=0))
                    peak_acceleration = float(np.max(np.linalg.norm(
                        np.diff(velocities, axis=0)[(dt[:-1] >= 0.018) & (dt[1:] >= 0.018)] / 0.020, axis=1
                    ), initial=0))
                else:
                    peak_speed = peak_acceleration = None
                last = carry[-1] if carry else {}
                row.update(seed=seed, variant=variant, grasp_offset_m=trial.grasp_offset_m,
                           carry_grip_rad=probe.carry_grip_rad, peak_sample_tcp_speed_m_s=peak_speed,
                           peak_sample_tcp_acceleration_m_s2=peak_acceleration,
                           carry_final_fixed_n=last.get("fixed_force_n"), carry_final_moving_n=last.get("moving_force_n"),
                           carry_final_clearance_m=last.get("cube_clearance_m"))
                rows.append(row)
                print(f"{trial.name}: {row['reason']} ({row['time_s']:.3f}s)", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("cadence", "transport"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy-config", type=Path, default=Path("policy_control_training.yaml"))
    parser.add_argument("--seeds", type=int, nargs="+", default=FAILED_SEEDS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.kind == "transport":
        rows = transport(args.out, args.seeds)
    else:
        rows = []
        for period in PERIODS:
            folder = args.out / f"{period * 1000:.0f}ms"
            folder.mkdir()
            row = replay(TRIALS[0], folder, period_s=period, policy_config_path=args.policy_config)
            rows.append(row)
            print(row, flush=True)
    write_csv(args.out / "summary.csv", rows)


if __name__ == "__main__":
    main()
