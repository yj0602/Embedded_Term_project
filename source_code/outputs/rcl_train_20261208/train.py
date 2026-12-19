"""Reverse curriculum stage 1 for the sensor36 policy (simulation only).

Single change against the final candidate's training (claude_sensor36_bc_sac_20261205 sac_e): the start-state
distribution. With probability 1 - p_official an episode starts from a successful demonstration replayed with its
executed actions up to a random step between the demo's lift and carry stage starts; the policy then acts and the
episode is truncated after `demo_cap` policy steps. Otherwise it starts from the official ready pose with a random
official spawn (seed 50000-59999). The replay updates the sensor36 features, so observations stay causal.
Rewards, success judgement, physics and the SAC/BC settings are those of sac_e. Demonstrations never enter the
replay buffer (the BC term samples them separately, as before).

The 30 diagnosis demos (first 30 clean, seeds 36107-36145) are excluded from training (all variants of the seed).

Run from source_code:
  python -B outputs/rcl_train_20261208/train.py --run rcl_stage1 --p-official 0.15
  python -B outputs/rcl_train_20261208/train.py --run control_official --p-official 1.0
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from pick_place_sac.policy_adapter import file_sha256
from pick_place_sac.sensor36 import CONTRACT, FLAGS, WarmStartSAC, deterministic_actions, make_env, new_model, relabel

OLD = HERE.parent / "grasp_curriculum_20261201/claude_sensor36_bc_sac_20261205"
REPLAY = OLD / "replay"
INIT = Path("policies/sensor36_final/policy.zip")
CONTROL = Path("policies/sensor36_final/policy_control.yaml")
CALIBRATION = Path("policies/sensor36_final/calibration.json")
PROTECTED = set(range(0, 10)) | set(range(36000, 36030)) | set(range(37000, 37030))
OFFICIAL_SEEDS = (50000, 60000)
LIFT, CARRY = 2, 3  # values of the demo `stages` array (first index = step k after which the flag holds)


def diagnosis_seeds(count=30):
    names = sorted(p.stem for p in REPLAY.glob("demos_*_clean.npz"))[:count]
    return {int(n.split("_")[1]) for n in names}


def hold_labels(labels, stages):
    """Gripper label capped at its lift-start closed value until the placed stage (bc_robust_20261208 --label hold)."""
    fixed = labels.copy()
    lift, placed = int(np.argmax(stages >= 2)), int(np.argmax(stages >= 4))
    fixed[lift:placed, 5] = np.minimum(fixed[lift:placed, 5], fixed[lift, 5])
    return fixed


def load_demos(exclude, bc_data="all", label="s1"):
    demos, obs, labels = [], [], []
    for path in sorted(REPLAY.glob("*.npz")):
        seed = int(path.stem.split("_")[1])
        # bc_data 's1_309': only the 309 S1 demos (demos_*, pilot_*) that sac_e used for its BC term (124,004 rows)
        if bc_data == "s1_309" and path.stem.split("_")[0] not in ("demos", "pilot"):
            continue
        with np.load(path) as data:
            obs.append(data["obs"])
            fixed = relabel(data["labels"]).astype(np.float32)
            labels.append(hold_labels(fixed, data["stages"]) if label == "hold" else fixed)
            if seed in exclude:
                continue
            stages = data["stages"]
            # Some perturbed demos go from stage 2 straight to 4, so the upper bound is the first stage >= 3.
            lift, carry = int(np.argmax(stages == LIFT)), int(np.argmax(stages >= CARRY))
            assert seed not in PROTECTED and 0 < lift < carry, path.stem
            demos.append(dict(name=path.stem, seed=seed, executed=data["executed"], lift=lift, carry=carry))
    # bc_data 'all' (default, the 12/8 RCL runs) uses all 627 replayed demos (251,545 rows); sac_e used 's1_309'.
    return demos, np.concatenate(obs), np.concatenate(labels)


class ReverseStart(gym.Wrapper):
    def __init__(self, env, demos, p_official, demo_cap, seed, drop_penalty=0.0):
        super().__init__(env)
        self.drop_penalty = drop_penalty
        self.demos, self.p_official, self.demo_cap = demos, p_official, demo_cap
        self.rng = np.random.default_rng(seed)
        self.start = None

    def reset(self, *, seed=None, options=None):
        if self.rng.random() < self.p_official:
            s = int(self.rng.integers(*OFFICIAL_SEEDS))
            obs, info = self.env.reset(seed=s)
            self.start = dict(kind="official", seed=s, k=0)
        else:
            demo = self.demos[int(self.rng.integers(len(self.demos)))]
            k = int(self.rng.integers(demo["lift"], demo["carry"] + 1))
            obs, info = self.env.reset(seed=demo["seed"])
            for action in demo["executed"][:k]:
                obs, _, term, trunc, info = self.env.step(action)
                assert not (term or trunc), demo["name"]
            self.start = dict(kind="demo", seed=demo["seed"], k=k, name=demo["name"])
        self.steps = 0
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        self.steps += 1
        if self.drop_penalty:
            # The existing airborne_grip_loss term (expert_env transport shaping, -2.5): counted only when both
            # jaws lose a loaded cube that is off the floor by >= 10 mm. A release on the floor is not penalized.
            lost = -self.drop_penalty * bool(info["contact_loss_events"])
            info["reward_terms"]["airborne_grip_loss"] = lost
            reward += lost
        if self.start["kind"] == "demo" and self.steps >= self.demo_cap and not term:
            trunc = True
        info["start"] = self.start
        return obs, reward, term, trunc, info


class Log(BaseCallback):
    def __init__(self, out, save_every):
        super().__init__()
        self.out, self.save_every = out, save_every
        self.file = (out / "episodes.csv").open("x", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["episode", "timesteps", "start", "seed", "k", *FLAGS, "steps", "end_reason",
                              "return", "ent_coef"])
        self.episode, self.returns, self.steps = 0, 0.0, 0
        self.tic = time.perf_counter()

    def _on_step(self):
        self.returns += float(self.locals["rewards"][0])
        self.steps += 1
        if self.locals["dones"][0]:
            info = self.locals["infos"][0]
            start = info["start"]
            self.episode += 1
            coef = float(torch.exp(self.model.log_ent_coef.detach()))
            self.writer.writerow([self.episode, self.num_timesteps, start["kind"], start["seed"], start["k"],
                                  *(int(bool(info[k])) for k in FLAGS), self.steps,
                                  info["end_reason"] or "cap", round(self.returns, 3), round(coef, 5)])
            self.file.flush()
            self.returns, self.steps = 0.0, 0
        if self.num_timesteps % self.save_every == 0:
            self.model.save(self.out / f"policy_sac_{self.num_timesteps}.zip")
            print("saved", self.num_timesteps, round(time.perf_counter() - self.tic), "s", flush=True)
        return True

    def _on_training_end(self):
        self.file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--p-official", type=float, required=True)
    parser.add_argument("--demo-cap", type=int, default=250)
    parser.add_argument("--total", type=int, default=20_000)
    parser.add_argument("--save-every", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=41000)
    parser.add_argument("--drop-penalty", type=float, default=0.0)
    parser.add_argument("--init", type=Path, default=INIT)
    parser.add_argument("--bc-data", choices=("all", "s1_309"), default="all")
    parser.add_argument("--label", choices=("s1", "hold"), default="s1")
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = HERE / args.run
    out.mkdir(exist_ok=False)
    held = diagnosis_seeds()
    demos, demo_obs, demo_labels = load_demos(held, args.bc_data, args.label)
    init = SAC.load(args.init, device="cpu")
    assert getattr(init, "sensor36_contract", None) == CONTRACT
    base = make_env(CONTROL, CALIBRATION, reward="basic_lift")
    env = ReverseStart(base, demos, args.p_official, args.demo_cap, args.seed, args.drop_penalty)
    # sac_e settings (meta.json of claude_sensor36_bc_sac_20261205/sac_e)
    model = new_model(base, seed=args.seed, cls=WarmStartSAC, learning_rate=1e-4, buffer_size=200_000,
                      learning_starts=4000, batch_size=256, tau=.005, gamma=.998, train_freq=4, gradient_steps=1,
                      ent_coef="auto_0.001")
    model.set_env(env)
    model.actor.load_state_dict(init.actor.state_dict())
    model.actor_delay, model.actor_lr = 1000, 3e-5
    model.demo_obs, model.demo_actions, model.demo_weight = torch.as_tensor(demo_obs), torch.as_tensor(demo_labels), 10.0
    with torch.no_grad():
        model.actor.log_std.bias.fill_(float(np.log(.02)))
    probe = demo_obs[:3000]
    gap = float(np.abs(deterministic_actions(model, probe) - deterministic_actions(init, probe)).max())
    meta = dict(init=str(args.init), init_sha256=file_sha256(args.init), bc_data=args.bc_data, label=args.label, output_equivalence_max_abs=gap,
                p_official=args.p_official, demo_cap=args.demo_cap, drop_penalty=args.drop_penalty, total=args.total, seed=args.seed,
                train_demos=len(demos), held_out_seeds=sorted(held), bc_rows=len(demo_obs),
                start_range="uniform k in [lift stage start, carry stage start] of the demo",
                official_seeds=OFFICIAL_SEEDS, sac="sac_e settings: lr 1e-4, gamma .998, tau .005, batch 256, "
                "train_freq 4, learning_starts 4000, ent auto_0.001, std .02, actor_delay 1000, actor_lr 3e-5, "
                "demo_weight 10, reward basic_lift, fresh critic, empty replay")
    print(json.dumps(meta), flush=True)
    if gap != 0.0:
        raise RuntimeError("actor does not reproduce the initial policy")
    with (out / "meta.json").open("x", encoding="utf-8") as stream:
        json.dump(meta, stream, indent=2)
    tic = time.perf_counter()
    try:
        model.learn(total_timesteps=args.total, callback=Log(out, args.save_every), log_interval=None)
    finally:
        with (out / "learn.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(timesteps=int(model.num_timesteps), wall_s=time.perf_counter() - tic,
                           updates=int(model._n_updates),
                           ent_coef_final=float(torch.exp(model.log_ent_coef.detach()))), stream, indent=2)
        env.close()
    print("init unchanged", file_sha256(args.init) == meta["init_sha256"], flush=True)


if __name__ == "__main__":
    main()
