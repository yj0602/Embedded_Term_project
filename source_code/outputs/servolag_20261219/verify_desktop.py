"""Check that another PC reproduces this simulation exactly before running round_r2_desktop.sh there.
Runs teacher v11gP on dev 36000-36002 under 0:0:0 and 0.04:6:0:1.3:1 and compares every episode with the laptop's
eval_teacher_v11gP_g.json (steps, end time, reward, stages). Prints MATCH or the differences.
Run from source_code:  python -B outputs/servolag_20261219/verify_desktop.py
"""
import json
import subprocess
import sys
from pathlib import Path

D = Path("outputs/servolag_20261219")
out = D / "verify_desktop_run.json"
if out.exists():
    out.unlink()
subprocess.run([sys.executable, "-B", str(D / "eval_real.py"), "teacher:teacher_v11gP", "--control",
                str(D / "policy_control_cmd.yaml"), "--conds", "0:0:0", "0.04:6:0:1.3:1", "--no-central",
                "--dev-count", "3", "--workers", "6", "--out", str(out)], check=True)
ref = json.loads((D / "eval_teacher_v11gP_g.json").read_text(encoding="utf-8"))["report"]["teacher:teacher_v11gP"]
new = json.loads(out.read_text(encoding="utf-8"))["report"]["teacher:teacher_v11gP"]
keys = ("steps", "time_s", "reward", "is_success", "placed", "steady_grasp")
bad = 0
for cond in ("0:0:0", "0.04:6:0:1.3:1"):
    laptop = {e["seed"]: e for e in ref[cond]["dev"]["episodes"]}
    for e in new[cond]["dev"]["episodes"]:
        diff = {k: (laptop[e["seed"]][k], e[k]) for k in keys if laptop[e["seed"]][k] != e[k]}
        print(cond, e["seed"], "MATCH" if not diff else f"DIFF (laptop, this PC) {diff}")
        bad += bool(diff)
import mujoco, torch, stable_baselines3, numpy  # noqa: E401,E402
print("versions: python", sys.version.split()[0], "mujoco", mujoco.__version__, "torch", torch.__version__,
      "sb3", stable_baselines3.__version__, "numpy", numpy.__version__)
print("laptop:   python 3.12.2 mujoco 3.11.0 torch 2.9.1+cpu sb3 2.9.2 numpy 1.26.4")
print("RESULT:", "MATCH - run round_r2_desktop.sh" if not bad else f"{bad} episode(s) differ - do not mix results")
