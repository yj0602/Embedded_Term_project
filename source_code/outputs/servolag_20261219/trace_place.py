"""Diagnostics: trace the placing and release of an agent (teacher module or SAC zip) step by step.
Run from source_code:  python -B outputs/servolag_20261219/trace_place.py AGENT COND SEED
COND as in eval_real.py (0:0:0 or 0.04:6:0:1.3:1). Prints from the first step the cube is within 30 mm of the target."""
import importlib
from pathlib import Path
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path.cwd()), str(HERE), str(HERE.parent / "ref_teacher_20261209")]
from pick_place_sac.sensor36 import make_env  # noqa: E402
from real_servo import RealServo  # noqa: E402
name, cond, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
env = make_env(HERE / "policy_control_cmd.yaml", Path("policies/sensor36_v11g_sac/calibration.json"))
lag, band, sag, resp, gsag = ([float(v) for v in cond.split(":")] + [0.0, 0.0])[:5]
if lag or band or sag or resp or gsag:
    RealServo(env).set(lag, int(band), sag, resp, gsag)
if name.startswith("teacher:"):
    agent = importlib.import_module(name.split(":", 1)[1]).ReferenceTeacher(env)
else:
    from stable_baselines3 import SAC
    agent = SAC.load(name, device="cpu")
obs, info = env.reset(seed=seed)
half = env.target_side_length_m / 2
on = False
for k in range(800):
    a, _ = agent.predict(obs, deterministic=True)
    obs, r, term, trunc, info = env.step(a)
    center, lowest, rot, corners = env._physical_snapshot()
    off = center[:2] - env.target_center_xy_m
    if not on and np.linalg.norm(off) < .03 and env.tracker.lifted:
        on = True
    if on:
        tr = env.tracker
        yaw = np.degrees((np.arctan2(rot[1, 0], rot[0, 0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        tilt = np.degrees(np.arccos(np.clip(rot[2, 2], -1, 1)))
        margin = 1000 * (half - np.max(np.abs(corners[:, :2] - env.target_center_xy_m)))
        q = env.controller.joint_positions()
        ph = getattr(agent, "phase", "")
        print(f"{env.data.time:5.2f} {ph:8s} off=({1000*off[0]:+5.1f},{1000*off[1]:+5.1f}) yaw={yaw:+5.1f} tilt={tilt:4.1f} "
              f"margin={margin:+5.1f} clr={1000*(lowest-env.surface_z_m):5.1f} grip={q[5]:.2f} az={a[2]:+.2f} ag={a[5]:+.2f} "
              f"placed={int(tr.placed)} in={int(tr.inside)} rel={int(info['released'])} hold={tr.held_s:.2f}")
    if term or trunc:
        print("END", info["end_reason"], "success", info["is_success"])
        break
