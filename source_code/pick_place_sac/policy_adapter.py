"""One reset()/predict(obs33) interface for the existing 33D policies, and a no-output robot replay.

Both formats share the external contract ``pick-place-obs33-action6-v1``:

* SB3 SAC archives (``.zip``) loaded through :class:`SACInference`.
* Sensor-only student archives (``.pt``) loaded through ``load_student``. These keep a
  12-frame internal history, so ``reset()`` must be called at the start of every trial
  and ``predict`` exactly once per 40 ms control period.

``PolicyRobotDryRun`` reuses part C's ``RobotDryRun`` for recorded robot
feedback. It never publishes a command.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np
import yaml

from .inference import ACTION_SIZE, CONTRACT, OBSERVATION_SIZE, SACInference, normalized_vector
from .observation import PolicyObservation
from .real_robot_dry_run import DEFAULT_TASK, ReplayVision, RobotDryRun
from .real_robot_feedback import NS_PER_SECOND, aligned_feedback, vector
from .record_robot_feedback import JOINT_NAMES, JOINT_TOPIC, POSE_TOPIC


BUNDLE_VERSION = "pick-place-obs33-policy-bundle-v1"
# MuJoCo EE frame = course FK (/ee_pose) frame @ SIM_FROM_POSE. Measured constant to 1e-5
# over random poses: the policy's approach axis (MuJoCo EE x) is the /ee_pose z axis.
SIM_FROM_POSE = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])


def file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def control_hash_matches(path, expected):
    """Accept the same control file across Git's LF and CRLF checkouts."""
    raw = Path(path).read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return any(sha256(data).hexdigest() == expected for data in (raw, lf, lf.replace(b"\n", b"\r\n")))


def quaternion_matrix(xyzw):
    qx, qy, qz, qw = np.asarray(xyzw, dtype=float) / np.linalg.norm(xyzw)
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
    ])


def policy_approach_axis(quaternion_xyzw):
    """Approach axis in the training convention from an /ee_pose orientation (base_link)."""
    return quaternion_matrix(quaternion_xyzw) @ SIM_FROM_POSE[:, 0]


class PolicyAdapter:
    """Validated 33 -> 6 inference for SB3 SAC archives and sensor-only student archives."""

    def __init__(self, path):
        self.path = Path(path)
        self.sha256 = file_sha256(self.path)
        self.contract = CONTRACT
        if self.path.suffix == ".zip" and _is_sensor36(self.path):
            from .sensor36 import Sensor36Policy

            # The 33 -> 36 map (latched last detection) runs inside the adapter; the external contract is unchanged.
            self.kind = "sensor36"
            self._policy = Sensor36Policy.load(self.path)
            self.history_frames = 0
        elif self.path.suffix == ".zip":
            self.kind = "sb3_sac"
            self._policy = SACInference(self.path)
            self.history_frames = 0
        else:
            import torch

            from .student_policy import STUDENT_CONTRACT, load_student

            archive = torch.load(self.path, weights_only=True, map_location="cpu")
            if archive.get("contract") != STUDENT_CONTRACT or STUDENT_CONTRACT != CONTRACT:
                raise ValueError(f"Student archive must declare {CONTRACT}")
            self.kind = "student"
            self._policy = load_student(self.path)
            network = self._policy.network
            self.history_frames = len(self._policy.history.offsets) if network.history else 0
        self.calls = 0

    def reset(self):
        """Start a new trial. Clears the student's or sensor36 policy's sensor memory and history."""
        if self.kind in ("student", "sensor36"):
            self._policy.reset()
        self.calls = 0

    def predict(self, obs33):
        obs = normalized_vector(obs33, OBSERVATION_SIZE, "Observation")
        self.calls += 1
        action = self._policy.predict(obs)
        return normalized_vector(action, ACTION_SIZE, "Action")

    def advance_sensor_time(self, elapsed_s):
        if self.kind == "sensor36":
            self._policy.advance_time(elapsed_s)

    def sensor36_cube_input(self):
        """Read the cube state latched by the Sensor36 features during prediction."""
        features = self._policy.features
        return dict(
            policy_cube_xy_m=features.cube.tolist() if features.seen else None,
            policy_cube_yaw_rad=float(np.arctan2(*features.yaw) / 4) if features.seen else None,
            policy_cube_yaw_sin_cos=features.yaw.tolist() if features.seen else None,
        )

    def describe(self):
        return dict(path=str(self.path), sha256=self.sha256, kind=self.kind, contract=self.contract,
                    history_frames=self.history_frames, reset_required=self.kind != "sb3_sac")


def _is_sensor36(path):
    import zipfile

    from .sensor36 import CONTRACT as SENSOR36

    with zipfile.ZipFile(path) as archive:
        return SENSOR36 in archive.read("data").decode("utf-8", "replace")


def export_bundle(policy_path, control_path, out_dir, env):
    """Write a new folder with the policy, its control profile and normalization bounds."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    adapter = PolicyAdapter(policy_path)
    name = "policy" + Path(policy_path).suffix
    shutil.copyfile(policy_path, out_dir / name)
    shutil.copyfile(control_path, out_dir / "policy_control.yaml")
    ctl = env.controller
    run = dict(
        bundle_version=BUNDLE_VERSION, contract=CONTRACT, policy_file=name, policy_kind=adapter.kind,
        policy_sha256=adapter.sha256, source_policy=str(policy_path), history_frames=adapter.history_frames,
        reset_required=adapter.kind != "sb3_sac", control_period_s=float(env.control_period_s),
        control_sha256=file_sha256(out_dir / "policy_control.yaml"),
        effective_joint_low_rad=ctl.low.tolist(), effective_joint_high_rad=ctl.high.tolist(),
        tcp_workspace_m=ctl.workspace.tolist(), target_center_xy_m=env.target_center_xy_m.tolist(),
        max_physics_time_s=float(env.max_physics_time_s),
        approach_axis="z axis of the base_link /ee_pose orientation (MuJoCo EE x axis)",
        hardware_validated=False,
    )
    (out_dir / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    if file_sha256(out_dir / name) != adapter.sha256:
        raise RuntimeError("Copied policy differs from the source")
    return out_dir


class _PolicyAxisObservation:
    """Pass C's observation build through, replacing only the approach axis convention."""

    def __init__(self, inner, owner):
        self.inner, self.owner = inner, owner

    def build(self, **kwargs):
        frame = self.owner.current_frame
        if self.owner.approach == "policy":
            kwargs["approach_axis"] = policy_approach_axis(frame.quaternion_xyzw)
        return self.inner.build(**kwargs)


class PolicyRobotDryRun(RobotDryRun):
    """Part C's recorded-feedback replay with a policy bundle. No command is published.

    ``approach='policy'`` feeds the /ee_pose z axis (training convention).
    ``approach='pose_x'`` keeps RobotDryRun's original x axis, for comparison only.
    """

    def __init__(self, bundle_dir, *, period_s, vision_records=(), assume_stationary_hold=False,
                 approach="policy"):
        bundle_dir = Path(bundle_dir)
        run = json.loads((bundle_dir / "run.json").read_text(encoding="utf-8"))
        self.config = yaml.safe_load((bundle_dir / "policy_control.yaml").read_text(encoding="utf-8"))
        task = yaml.safe_load(DEFAULT_TASK.read_text(encoding="utf-8"))
        low = vector(run.get("effective_joint_low_rad"), 6)
        high = vector(run.get("effective_joint_high_rad"), 6)
        workspace = np.asarray(self.config["tcp_workspace_m"], dtype=float)
        if (
            run.get("contract") != CONTRACT or low is None or high is None or np.any(low >= high)
            or workspace.shape != (3, 2) or not np.isfinite(workspace).all()
            or np.any(workspace[:, 0] >= workspace[:, 1])
            or not control_hash_matches(bundle_dir / "policy_control.yaml", run.get("control_sha256"))
        ):
            raise ValueError("Invalid policy bundle")
        if approach not in ("policy", "pose_x"):
            raise ValueError("approach must be 'policy' or 'pose_x'")
        self.limits = low, high
        self.workspace = workspace
        self.trained_period_s = float(run["control_period_s"])
        self.preview_period_s = period_s
        self.max_time_s = float(task["episode"]["max_physics_time_s"])

        class Bounds:
            pass

        bounds = Bounds()
        bounds.low, bounds.high, bounds.workspace = low, high, workspace
        self.observation = _PolicyAxisObservation(
            PolicyObservation(bounds, task["target"]["center_xy_m"], self.max_time_s, self.config["observation"]),
            self,
        )
        self.policy = PolicyAdapter(bundle_dir / run["policy_file"])
        if self.policy.sha256 != run["policy_sha256"]:
            raise ValueError("Policy file does not match the bundle hash")
        self.vision = ReplayVision(vision_records)
        self.assume_stationary_hold = assume_stationary_hold
        self.hold_reference = None
        self.approach = approach
        self.current_frame = None

    def reset(self):
        """Call when the robot is at the ready pose before a new trial."""
        self.policy.reset()
        self.observation.inner.reset()
        self.hold_reference = None

    def preview(self, frame, *, action_only=False):
        self.current_frame = frame
        calls = self.policy.calls
        result = super().preview(frame, action_only=action_only)
        result["policy_kind"] = self.policy.kind
        result["approach_axis_source"] = self.approach
        # A blocked frame skips predict; a student history then lags the robot by one period.
        result["policy_called"] = self.policy.calls > calls
        return result


# ---------------------------------------------------------------------------------------------
# Simulation checks


class _RecordingDetector:
    def __init__(self, inner):
        self.inner = inner
        self.calls = []

    def detect(self):
        detection = self.inner.detect()
        self.calls.append((float(self.inner.env.data.time), detection))
        return detection

    def reset(self):
        reset = getattr(self.inner, "reset", None)
        if reset is not None:
            reset()


def make_paired_env(control, calibration):
    from .direct_sac import FastTopMaskDetector
    from .student_pilot import PairedEnv

    cal = json.loads(Path(calibration).read_text(encoding="utf-8"))
    cal["transport_shaping"] = True
    env = PairedEnv(policy_config_path=control, calibration=cal)
    env.detector = FastTopMaskDetector(env, env.controller.config["observation"])
    return env


def sim_episode(env, policy, seed, steps, *, record=False, base_ns=1_800_000_000_000_000_000):
    """Run the adapter in MuJoCo; optionally emit recorder-format feedback and B-format vision."""
    env.reset(seed=seed)
    policy.reset()
    detector = env.detector
    recorder = _RecordingDetector(detector) if record else None
    if record:
        env.detector = recorder
    observations, actions, joints, poses = [], [], [], []
    try:
        for _ in range(steps):
            t = float(env.data.time)
            obs = env.sensor()
            action = policy.predict(obs)
            observations.append(obs)
            actions.append(action)
            if record:
                ctl = env.controller
                stamp = base_ns + round(t * NS_PER_SECOND)
                pose_rotation = env.robot.eef_rotation() @ SIM_FROM_POSE.T
                wxyz = np.zeros(4)
                mujoco.mju_mat2Quat(wxyz, pose_rotation.reshape(-1))
                joints.append(dict(
                    topic=JOINT_TOPIC, source_stamp_ns=stamp, received_ros_ns=stamp + 1_000_000,
                    joint_names=list(JOINT_NAMES), joint_position_rad=ctl.joint_positions().tolist(),
                    joint_velocity_rad_s=env.data.qvel[ctl.qvel_index].tolist(),
                    last_applied_target_rad=env.data.ctrl[ctl.actuators].tolist(),
                    last_applied_target_stamp_ns=stamp,
                ))
                poses.append(dict(
                    topic=POSE_TOPIC, source_stamp_ns=stamp, received_ros_ns=stamp + 1_000_000,
                    frame_id="base_link", tcp_xyz_m=env.robot.eef_position().tolist(),
                    tcp_quaternion_xyzw=[*wxyz[1:], wxyz[0]],
                ))
            *_, term, trunc, _ = env.step(action)
            if term or trunc:
                break
    finally:
        env.detector = detector
    vision = []
    if record:
        plane_z = env.surface_z_m + env.cube_side_length_m / 2
        for t, detection in recorder.calls:
            stamp = base_ns + round(t * NS_PER_SECOND)
            row = dict(stamp_s=stamp / NS_PER_SECOND, received_ros_ns=stamp, frame_id="base_link", valid=False)
            if detection is not None:
                row.update(valid=True, center_xyz_m=[*np.asarray(detection.plane_xy_m).tolist(), plane_z],
                           yaw_rad=float(detection.yaw_rad))
            vision.append(row)
    feedback = [record for pair in zip(joints, poses) for record in pair]
    return np.asarray(observations), np.asarray(actions), feedback, vision


def replay(bundle, feedback, vision, period_s, approach="policy"):
    runner = PolicyRobotDryRun(bundle, period_s=period_s, vision_records=vision, approach=approach)
    runner.reset()
    return [runner.preview(frame) for frame in aligned_feedback(feedback)]


def observation_replay(bundle, feedback, vision):
    """Build obs33 from recorded feedback with the same PolicyObservation and B replay as C,
    without C's safety gates, and run the policy on every frame."""
    runner = PolicyRobotDryRun(bundle, period_s=.04, vision_records=vision)
    runner.reset()
    observations, actions = [], []
    for frame in aligned_feedback(feedback):
        runner.current_frame = frame
        runner.vision.update(frame)
        obs = runner.observation.build(
            time_s=frame.time_s, q=frame.position, qvel=frame.velocity, command=frame.last_target,
            tcp_xyz=frame.tcp_xyz_m, approach_axis=None, detector=runner.vision,
        )
        observations.append(obs)
        actions.append(runner.policy.predict(obs))
    return np.asarray(observations), np.asarray(actions)


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def check(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    env = make_paired_env(args.control, args.calibration)
    report = dict(control=str(args.control), control_sha256=file_sha256(args.control),
                  calibration=str(args.calibration), seeds=args.seeds, steps=args.steps, policies={})
    try:
        for name, path in zip(args.names, args.policy, strict=True):
            bundle = export_bundle(path, args.control, out / f"bundle_{name}", env)
            adapter = PolicyAdapter(bundle / json.loads((bundle / "run.json").read_text())["policy_file"])
            entry = dict(policy=adapter.describe(), episodes=[])
            for seed in args.seeds:
                obs_a, act_a, feedback, vision = sim_episode(env, adapter, seed, args.steps, record=True)
                obs_b, act_b, *_ = sim_episode(env, adapter, seed, args.steps)
                direct = _direct_actions(env, path, seed, args.steps)
                started = time.perf_counter()
                fixed = replay(bundle, feedback, vision, args.preview_period)
                elapsed = time.perf_counter() - started
                original = replay(bundle, feedback, vision, args.preview_period, approach="pose_x")
                obs_r, act_r = observation_replay(bundle, feedback, vision)
                write_jsonl(out / f"{name}_{seed}_feedback.jsonl", feedback)
                write_jsonl(out / f"{name}_{seed}_vision.jsonl", vision)
                write_jsonl(out / f"{name}_{seed}_dry_run.jsonl", fixed)
                row = _compare(seed, obs_a, act_a, obs_b, act_b, direct, fixed, original, elapsed)
                row["summary"].update(_observation_match(obs_a, act_a, obs_r, act_r))
                row["c_ik_vs_sim_targets"] = _target_match(fixed, feedback)
                entry["episodes"].append(row)
                print(name, seed, json.dumps(entry["episodes"][-1]["summary"]), flush=True)
            report["policies"][name] = entry
    finally:
        env.close()
    (out / "adapter_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def _direct_actions(env, path, seed, steps):
    """Actions from the original training/evaluation loader, without the adapter."""
    if Path(path).suffix == ".zip" and _is_sensor36(path):
        from .sensor36 import Sensor36Policy

        policy = Sensor36Policy.load(path)
        reset = policy.reset
    elif Path(path).suffix == ".zip":
        policy = SACInference(path)
        reset = lambda: None
    else:
        from .student_policy import load_student

        policy = load_student(path)
        reset = policy.reset
    env.reset(seed=seed)
    reset()
    actions = []
    for _ in range(steps):
        action = policy.predict(env.sensor())
        actions.append(action)
        *_, term, trunc, _ = env.step(action)
        if term or trunc:
            break
    return np.asarray(actions)


def _prefix(rows):
    """Frames before C's gates first skip predict; afterwards a student history lags the robot."""
    out = []
    for row in rows:
        if not row.get("policy_called"):
            break
        out.append(row)
    return out


def _observation_match(obs_a, act_a, obs_r, act_r):
    n = min(len(obs_a), len(obs_r))
    return dict(observation_replay_frames=n,
                observation_replay_obs_max_abs=float(np.abs(obs_r[:n] - obs_a[:n]).max()),
                observation_replay_action_max_abs=float(np.abs(act_r[:n] - act_a[:n]).max()))


def _target_match(fixed, feedback):
    """C's IK candidate at frame k against the MuJoCo controller target applied after frame k."""
    applied = [r["last_applied_target_rad"] for r in feedback if r["topic"] == JOINT_TOPIC]
    diffs = []
    for k, row in enumerate(fixed[:-1]):
        if row["status"] == "candidate" and row.get("joint_target_rad"):
            target = np.asarray(list(row["joint_target_rad"].values()))
            diffs.append(np.abs(target - np.asarray(applied[k + 1])))
    if not diffs:
        return None
    diffs = np.asarray(diffs)
    return dict(frames=len(diffs), per_joint_median_rad=np.median(diffs, axis=0).tolist(),
                per_joint_max_rad=diffs.max(axis=0).tolist(), joints=list(JOINT_NAMES))


def _compare(seed, obs_a, act_a, obs_b, act_b, direct, fixed, original, elapsed):
    called = [r for r in fixed if r.get("policy_called")]
    prefix = _prefix(fixed)
    n = len(prefix)
    replay_obs = np.asarray([r["observation"] for r in prefix])
    replay_act = np.asarray([r["action"] for r in prefix])
    orig_prefix = _prefix(original)[:n]
    orig_act = np.asarray([r["action"] for r in orig_prefix])
    blocked = [r["reasons"] for r in fixed if r["status"] == "blocked"]
    summary = dict(
        steps=len(act_a), reset_repeat_max_abs=float(np.abs(act_a - act_b).max()) if len(act_a) == len(act_b) else None,
        adapter_vs_loader_max_abs=float(np.abs(act_a - direct).max()) if len(direct) == len(act_a) else None,
        replay_frames=len(fixed), replay_policy_calls=len(called),
        replay_candidates=sum(r["status"] == "candidate" for r in fixed),
        replay_prefix_frames=n,
        replay_prefix_obs_max_abs=float(np.abs(replay_obs - obs_a[:n]).max()) if n else None,
        replay_prefix_action_max_abs=float(np.abs(replay_act - act_a[:n]).max()) if n else None,
        pose_x_axis_obs_max_abs=float(np.abs(np.asarray([r["observation"] for r in orig_prefix]) - obs_a[:len(orig_prefix)]).max()) if len(orig_prefix) else None,
        pose_x_axis_action_max_abs=float(np.abs(orig_act - act_a[:len(orig_act)]).max()) if len(orig_act) else None,
        pose_x_axis_action_mean_abs=float(np.abs(orig_act - act_a[:len(orig_act)]).mean()) if len(orig_act) else None,
        inference_ms_p95=float(np.percentile([r["inference_ms"] for r in called], 95)) if called else None,
        ik_ms_p95=float(np.percentile([r["ik_ms"] for r in called], 95)) if called else None,
        replay_wall_s=elapsed,
    )
    reasons = {}
    for row in blocked:
        for reason in row:
            reasons[reason] = reasons.get(reason, 0) + 1
    return dict(seed=seed, summary=summary, blocked_reasons=reasons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    exp = sub.add_parser("export", help="Write a new policy bundle folder")
    exp.add_argument("--policy", type=Path, required=True)
    exp.add_argument("--control", type=Path, required=True)
    exp.add_argument("--calibration", type=Path, required=True)
    exp.add_argument("--out", type=Path, required=True)
    chk = sub.add_parser("check", help="Adapter, reset, loader and no-output replay consistency in MuJoCo")
    chk.add_argument("--policy", type=Path, action="append", required=True)
    chk.add_argument("--names", nargs="+", required=True)
    chk.add_argument("--control", type=Path, required=True)
    chk.add_argument("--calibration", type=Path, required=True)
    chk.add_argument("--out", type=Path, required=True)
    chk.add_argument("--seeds", type=int, nargs="+", default=[22101, 22102])
    chk.add_argument("--steps", type=int, default=250)
    chk.add_argument("--preview-period", type=float, default=0.04)
    args = parser.parse_args()
    if args.mode == "export":
        env = make_paired_env(args.control, args.calibration)
        try:
            print(export_bundle(args.policy, args.control, args.out, env))
        finally:
            env.close()
        return
    if min(args.seeds) < 22000:
        parser.error("Use development seeds (>= 22000)")
    check(args)


if __name__ == "__main__":
    main()
