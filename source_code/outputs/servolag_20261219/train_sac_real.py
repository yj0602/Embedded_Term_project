"""(servolag_20261219 copy of robust_20261210/train_sac_robust.py) BC-regularized SAC where every training episode
draws real-robot servo conditions (real_servo.RandomRealServo: sensing lag 150-250 ms, deadband 5-8 ticks, lift sag
0-0.10 rad, each 0 with p 0.25) instead of command latency / deadband, with the 12/19 action base
(policy_control_cmd.yaml, xyz_reference: command). Same SAC settings, reward (basic_lift), official starts, BC-term data
(--data, never in the replay buffer) and demo weight. Pass --init (the BC actor) and --data.

Run from source_code:  python -B outputs/servolag_20261219/train_sac_real.py --run NAME --seed S --init P --data D [D ...]
"""
import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "ref_teacher_20261209"
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REF))
sys.path.insert(0, str(HERE.parent / "rcl_train_20261208"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import SAC  # noqa: E402

from pick_place_sac.policy_adapter import file_sha256  # noqa: E402
from pick_place_sac.sensor36 import CONTRACT, WarmStartSAC, deterministic_actions, make_env, new_model  # noqa: E402
from train import CALIBRATION, CONTROL, Log, ReverseStart  # noqa: E402  (rcl_train_20261208/train.py)
from train_sac import bc_data  # noqa: E402  (ref_teacher_20261209/train_sac.py)
from real_servo import RandomRealServo  # noqa: E402
CONTROL = HERE / "policy_control_cmd.yaml"  # noqa: F811  (12/19 action base)

INIT = Path("policies/sensor36_v11g_sac/policy.zip")
DATA = (REF / "demos_v11g", REF / "dagger_v11g/iter1")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=43000)
    ap.add_argument("--total", type=int, default=40_000)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--init", type=Path, default=INIT)
    ap.add_argument("--actor-lr", type=float, default=3e-5)
    ap.add_argument("--actor-delay", type=int, default=1000)
    ap.add_argument("--demo-weight", type=float, default=1000.0)
    ap.add_argument("--data", nargs="+", type=Path, default=list(DATA))
    a = ap.parse_args()
    torch.set_num_threads(2)
    out = HERE / a.run
    out.mkdir(exist_ok=False)
    demo_obs, demo_labels = bc_data(a.data)
    init = SAC.load(a.init, device="cpu")
    assert getattr(init, "sensor36_contract", None) == CONTRACT
    import pick_place_sac.sensor36 as s36
    s36.NET = dict(init.policy_kwargs["net_arch"])
    base = make_env(CONTROL, CALIBRATION, reward="basic_lift")
    randomizer = RandomRealServo(base, np.random.default_rng([a.seed, 7]))
    env = ReverseStart(base, [], 1.0, 250, a.seed)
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
    meta = dict(init=str(a.init), init_sha256=file_sha256(a.init), net_arch=s36.NET, bc_data=[str(p) for p in a.data],
                bc_rows=len(demo_obs), output_equivalence_max_abs=gap, actor_lr=a.actor_lr, actor_delay=a.actor_delay,
                demo_weight=a.demo_weight, total=a.total, seed=a.seed, p_official=1.0,
                control=str(CONTROL), randomization=dict(lag_s=list(randomizer.lag), deadband_ticks=list(randomizer.band), lift_sag_rad=list(randomizer.sag), p_zero=randomizer.p_zero,
                                   draw="uniform, independent, per episode"),
                sac="as sacw11g: lr 1e-4, gamma .998, tau .005, batch 256, train_freq 4, learning_starts 4000, "
                    "ent auto_0.001, std .02, reward basic_lift, fresh critic, empty replay")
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
                           updates=int(model._n_updates), ent_coef_final=float(torch.exp(model.log_ent_coef.detach())),
                           draws=len(randomizer.draws)), f, indent=2)
        env.close()


if __name__ == "__main__":
    main()
