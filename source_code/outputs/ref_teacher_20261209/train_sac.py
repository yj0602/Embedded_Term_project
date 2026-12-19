"""SAC fine-tuning of the DAgger student (simulation only).

Same SAC/BC settings as the final candidate's SAC (sac_e, reused through rcl_train_20261208/train.py with
--p-official 1.0, i.e. official starts only), with two changes that belong together:
  - the initial actor is the DAgger student (default swa1_seed2/policy_bc_32000.zip);
  - the BC term samples the student's own training data (reference-teacher demonstrations + DAgger iteration 1,
    teacher labels), not the old clock-based demonstrations. The data never enter the replay buffer.

Run from source_code:  python -B outputs/ref_teacher_20261209/train_sac.py --run sac_dagger_s41000 --seed 41000
"""
import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(HERE.parent / "rcl_train_20261208"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import SAC  # noqa: E402

from pick_place_sac.policy_adapter import file_sha256  # noqa: E402
from pick_place_sac.sensor36 import CONTRACT, WarmStartSAC, deterministic_actions, make_env, new_model  # noqa: E402
from train import CALIBRATION, CONTROL, Log, ReverseStart  # noqa: E402  (rcl_train_20261208/train.py)

INIT = HERE / "swa1_seed2/policy_bc_32000.zip"
DATA = (HERE / "demos", HERE / "dagger/iter1")


def bc_data(folders):
    obs, labels = [], []
    for folder in folders:
        for path in sorted(Path(folder).glob("*.npz")):
            with np.load(path) as d:
                if bool(d["success"]) or ("relabelled" in d.files and bool(d["relabelled"])):
                    obs.append(d["obs"]); labels.append(d["labels"])
    return np.concatenate(obs).astype(np.float32), np.concatenate(labels).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=41000)
    ap.add_argument("--total", type=int, default=40_000)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--init", type=Path, default=INIT)
    ap.add_argument("--actor-lr", type=float, default=3e-5)
    ap.add_argument("--actor-delay", type=int, default=1000, help="gradient updates before the actor starts moving")
    ap.add_argument("--demo-weight", type=float, default=10.0)
    ap.add_argument("--data", nargs="+", type=Path, default=list(DATA), help="BC-term data folders (default: demos + dagger/iter1)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    out = HERE / a.run
    out.mkdir(exist_ok=False)
    demo_obs, demo_labels = bc_data(a.data)
    init = SAC.load(a.init, device="cpu")
    assert getattr(init, "sensor36_contract", None) == CONTRACT
    import pick_place_sac.sensor36 as s36
    s36.NET = dict(init.policy_kwargs["net_arch"])   # the initial policy's network sizes (default NET, wide1: pi 256x3)
    base = make_env(CONTROL, CALIBRATION, reward="basic_lift")
    env = ReverseStart(base, [], 1.0, 250, a.seed)   # p_official 1.0: official ready pose, spawn seeds 50000-59999
    model = new_model(base, seed=a.seed, cls=WarmStartSAC, learning_rate=1e-4, buffer_size=200_000,
                      learning_starts=4000, batch_size=256, tau=.005, gamma=.998, train_freq=4, gradient_steps=1,
                      ent_coef="auto_0.001")
    model.set_env(env)
    model.actor.load_state_dict(init.actor.state_dict())
    model.actor_delay, model.actor_lr = a.actor_delay, a.actor_lr
    model.demo_obs, model.demo_actions, model.demo_weight = torch.as_tensor(demo_obs), torch.as_tensor(demo_labels), a.demo_weight
    with torch.no_grad():
        model.actor.log_std.bias.fill_(float(np.log(.02)))
    probe = demo_obs[:3000]
    gap = float(np.abs(deterministic_actions(model, probe) - deterministic_actions(init, probe)).max())
    meta = dict(init=str(a.init), net_arch=s36.NET, init_sha256=file_sha256(a.init), bc_data=[str(p) for p in a.data], bc_rows=len(demo_obs),
                output_equivalence_max_abs=gap, actor_lr=a.actor_lr, actor_delay=a.actor_delay, demo_weight=a.demo_weight, total=a.total, seed=a.seed, p_official=1.0,
                sac="sac_e settings: lr 1e-4, gamma .998, tau .005, batch 256, train_freq 4, learning_starts 4000, "
                    "ent auto_0.001, std .02, actor_delay 1000, actor_lr 3e-5, demo_weight 10, reward basic_lift, "
                    "fresh critic, empty replay")
    print(json.dumps(meta), flush=True)
    if gap != 0.0:
        raise RuntimeError("actor does not reproduce the initial policy")
    with (out / "meta.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    tic = time.perf_counter()
    try:
        model.learn(total_timesteps=a.total, callback=Log(out, a.save_every), log_interval=None)
    finally:
        with (out / "learn.json").open("x", encoding="utf-8") as f:
            json.dump(dict(timesteps=int(model.num_timesteps), wall_s=time.perf_counter() - tic,
                           updates=int(model._n_updates),
                           ent_coef_final=float(torch.exp(model.log_ent_coef.detach()))), f, indent=2)
        env.close()


if __name__ == "__main__":
    main()
