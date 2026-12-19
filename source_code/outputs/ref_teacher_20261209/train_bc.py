"""sensor36 BC from the reference-teacher demonstrations (simulation only).

Same recipe as bc_robust_20261208/train_bc.py (the final candidate's BC start): new actor (new_model, std .08),
actor mean only with clone_loss (capped_expert.fit), Adam 1e-4, batch 256, seed-level 10% validation.
Data: the successful episodes in demos/; labels are the teacher's actions unchanged (no S1 relabel: the teacher's
actions are already a function of the state).

Run from source_code:  python -B outputs/ref_teacher_20261209/train_bc.py --run bc_ref_seed0 --seed 0
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent
sys.path.insert(0, str(Path.cwd()))
import pick_place_sac  # noqa: E402

pick_place_sac.__path__.append(str(OUTPUTS / "archive_code_20261205/pick_place_sac"))
import numpy as np  # noqa: E402

from pick_place_sac.capped_expert import fit as bc_fit  # noqa: E402
from pick_place_sac.sensor36 import CONTRACT, make_env, new_model  # noqa: E402


def wide_model(env, pi, seed, std=.08):
    """new_model with another actor size (the critic stays [256, 256]); same initial std and sensor36 tags."""
    import math
    from dataclasses import asdict
    import torch
    from stable_baselines3 import SAC
    from pick_place_sac.sensor36 import Profile
    model = SAC("MlpPolicy", env, policy_kwargs=dict(net_arch=dict(pi=pi, qf=[256, 256])), seed=seed, device="cpu",
                verbose=0)
    with torch.no_grad():
        model.actor.log_std.weight.zero_()
        model.actor.log_std.bias.fill_(math.log(std))
    model.sensor36_contract = CONTRACT
    model.sensor36_profile = asdict(Profile.from_env(env))
    return model


def episodes(folders):
    out = []
    for folder in folders:
        for path in sorted(Path(folder).glob("*.npz")):
            with np.load(path) as d:
                # Teacher demonstrations: successful episodes only. DAgger files (relabelled): every visited state,
                # since the label is the teacher's action on that state whatever was executed.
                if bool(d["success"]) or ("relabelled" in d.files and bool(d["relabelled"])):
                    out.append((path.stem, int(path.stem.split("_")[0]), d["obs"].copy(), d["labels"].copy(), d["stages"].copy()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-at", default="2000,4000,8000")
    ap.add_argument("--data", nargs="+", default=[str(HERE / "demos")])
    ap.add_argument("--pi-arch", default="128,128", help="actor hidden layers (default: sensor36 NET, 128,128)")
    a = ap.parse_args()
    out = HERE / a.run
    out.mkdir(exist_ok=False)
    data = episodes(a.data)
    seeds = sorted({e[1] for e in data})
    rng = np.random.default_rng(a.seed)
    held = set(rng.choice(seeds, size=max(1, len(seeds) // 10), replace=False).tolist())
    train = [e for e in data if e[1] not in held]
    val = [e for e in data if e[1] in held]
    x, y = np.concatenate([e[2] for e in train]), np.concatenate([e[3] for e in train])
    validation = (np.concatenate([e[2] for e in val]), np.concatenate([e[3] for e in val]))
    env = make_env(Path("policies/sensor36_final/policy_control.yaml"), Path("policies/sensor36_final/calibration.json"))
    with closing(env):
        pi = [int(x) for x in a.pi_arch.split(",")]
        model = new_model(env, std=.08, seed=a.seed) if pi == [128, 128] else wide_model(env, pi, a.seed)
    save_at = tuple(int(s) for s in a.save_at.split(","))
    history = bc_fit(model, x, y, updates=max(save_at), lr=1e-4, seed=a.seed, save_at=save_at, out=out,
                     validation=validation)
    with (out / "fit.json").open("x", encoding="utf-8") as f:
        json.dump(dict(contract=CONTRACT, data=a.data, episodes=len(train), validation_episodes=len(val),
                       validation_seeds=sorted(held), rows=len(x), validation_rows=len(validation[0]),
                       stage_rows=np.bincount(np.concatenate([e[4] for e in train]), minlength=5).tolist(),
                       lr=1e-4, batch=256, seed=a.seed, pi_arch=a.pi_arch, initial_std=.08, history=history), f, indent=2)
    print(history[-1], flush=True)


if __name__ == "__main__":
    main()
