"""Reset, idle physics and rendering for a single free cube."""

from pathlib import Path
import sys

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "pick_place_config.yaml"
ROBOT_JOINTS = (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
)
CAMERAS = ("top_view", "front_view")


def _load_model(path: Path) -> mujoco.MjModel:
    if not path.is_file():
        raise FileNotFoundError(path)
    if sys.platform == "win32" and not str(path).isascii():
        # Same Unicode workaround as Push, without importing its environment.
        assets = {
            file.relative_to(path.parent).as_posix(): file.read_bytes()
            for file in path.parent.rglob("*")
            if file.is_file()
        }
        return mujoco.MjModel.from_xml_path(path.name, assets=assets)
    return mujoco.MjModel.from_xml_path(str(path))


class PickPlaceEnv(gym.Env):
    """Gymnasium environment with a single idle action for physics inspection.

    The observation is diagnostic ground truth: cube X, Y, Z in metres and yaw
    in radians in base_link. It is not the team's policy observation.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, *, config_path=None, render_mode=None):
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        self.render_mode = render_mode
        path = Path(config_path or DEFAULT_CONFIG).resolve()
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        self.model = _load_model((path.parent / config["model_path"]).resolve())
        self.data = mujoco.MjData(self.model)
        self._renderer = None

        self._base_site = self.model.site("baseframe").id
        self._floor = self.model.geom("floor").id
        self._cube = self.model.geom("object_cube_geom").id
        self._target = self.model.site("placement_target").id
        free_joint = self.model.joint("object_cube_free")
        self._cube_qpos = int(free_joint.qposadr[0])
        self._cube_dof = int(free_joint.dofadr[0])
        self._robot_qpos = [int(self.model.joint(name).qposadr[0]) for name in ROBOT_JOINTS]
        self._robot_actuators = [self.model.actuator(name).id for name in ROBOT_JOINTS]
        ready = config["robot"]
        self._ready_qpos = np.asarray(
            [*ready["ready_arm_qpos_rad"], ready["gripper"]["ready_qpos_rad"]],
            dtype=np.float64,
        )
        ctrl_limits = self.model.actuator_ctrlrange[self._robot_actuators]
        if (
            self._ready_qpos.shape != (len(ROBOT_JOINTS),)
            or not np.isfinite(self._ready_qpos).all()
            or (self._ready_qpos < ctrl_limits[:, 0]).any()
            or (self._ready_qpos > ctrl_limits[:, 1]).any()
        ):
            raise ValueError("Ready joint targets must fit the robot actuator ranges")

        spawn = config["spawn"]
        self._spawn_ranges = np.asarray([spawn[key] for key in ("x_m", "y_m", "yaw_rad")])
        self.cube_side_length_m = float(config["cube"]["side_length_m"])
        self.target_center_xy_m = np.asarray(config["target"]["center_xy_m"], dtype=np.float64)
        self.target_side_length_m = float(config["target"]["side_length_m"])
        self.max_physics_time_s = float(config["episode"]["max_physics_time_s"])
        self.success_hold_time_s = float(config["episode"]["success_hold_time_s"])
        self._idle_frame_skip = int(config["control"]["idle_frame_skip"])
        timestep = self.model.opt.timestep
        self._max_ticks = round(self.max_physics_time_s / timestep)
        if self._idle_frame_skip < 1 or self._max_ticks < 1 or not np.isclose(
            self._max_ticks * timestep, self.max_physics_time_s, rtol=0, atol=1e-9,
        ):
            raise ValueError("Idle step count and episode duration must use whole physics ticks")
        self.metadata = {**self.metadata, "render_fps": max(1, round(1 / (timestep * self._idle_frame_skip)))}
        self._physics_ticks = None

        mujoco.mj_forward(self.model, self.data)
        base_rotation = self._base_rotation()
        floor_rotation = self.data.geom_xmat[self._floor].reshape(3, 3)
        if not np.allclose(floor_rotation[:, 2], base_rotation[:, 2]):
            raise ValueError("The floor normal must align with base_link +Z")
        floor_center_z = self._world_to_base(self.data.geom_xpos[self._floor])[2]
        self.surface_z_m = float(floor_center_z + self.model.geom_size[self._floor, 2])
        if not np.allclose(self.model.geom_size[self._cube], self.cube_side_length_m / 2):
            raise ValueError("Configured cube size does not match the scene")
        target_position = self._world_to_base(self.data.site_xpos[self._target])
        target_rotation = self.data.site_xmat[self._target].reshape(3, 3)
        if (
            self.model.site_type[self._target] != mujoco.mjtGeom.mjGEOM_BOX
            or not np.allclose(target_position[:2], self.target_center_xy_m)
            or not np.allclose(self.model.site_size[self._target, :2], self.target_side_length_m / 2)
            or not np.allclose(target_rotation, base_rotation)
        ):
            raise ValueError("Configured target does not match the scene's base-aligned box site")

        self.action_space = spaces.Discrete(1)
        self.observation_space = spaces.Box(
            low=np.array([-np.inf, -np.inf, -np.inf, -np.pi]),
            high=np.array([np.inf, np.inf, np.inf, np.pi]),
            dtype=np.float64,
        )

    def _base_rotation(self):
        return self.data.site_xmat[self._base_site].reshape(3, 3)

    def _world_to_base(self, point):
        return self._base_rotation().T @ (point - self.data.site_xpos[self._base_site])

    def _base_to_world(self, point):
        return self.data.site_xpos[self._base_site] + self._base_rotation() @ point

    def _place_cube(self, x, y, yaw):
        position = np.array([x, y, self.surface_z_m + self.cube_side_length_m / 2])
        base_quat = np.empty(4)
        cube_quat = np.empty(4)
        mujoco.mju_mat2Quat(base_quat, self.data.site_xmat[self._base_site])
        local_yaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        mujoco.mju_mulQuat(cube_quat, base_quat, local_yaw)
        self.data.qpos[self._cube_qpos:self._cube_qpos + 3] = self._base_to_world(position)
        self.data.qpos[self._cube_qpos + 3:self._cube_qpos + 7] = cube_quat
        self.data.qvel[self._cube_dof:self._cube_dof + 6] = 0

    def _state(self, *, end_reason=""):
        position = self._world_to_base(self.data.geom_xpos[self._cube])
        rotation = self._base_rotation().T @ self.data.geom_xmat[self._cube].reshape(3, 3)
        yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        contacts = set()
        for contact in self.data.contact:
            first, second = int(contact.geom1), int(contact.geom2)
            if first == self._cube:
                contacts.add(second)
            elif second == self._cube:
                contacts.add(first)
        other_contacts = tuple(self.model.geom(i).name for i in sorted(contacts - {self._floor}))
        return np.array([*position, yaw]), {
            "coordinate_frame": "base_link",
            "physics_time_s": float(self.data.time),
            "cube_floor_contact": self._floor in contacts,
            "cube_other_contacts": other_contacts,
            "end_reason": end_reason,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._physics_ticks = None
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._robot_qpos] = self._ready_qpos
        self.data.ctrl[self._robot_actuators] = self._ready_qpos
        mujoco.mj_forward(self.model, self.data)
        spawn = (options or {}).get("diagnostic_spawn")
        if spawn is None:
            spawn = self.np_random.uniform(*self._spawn_ranges.T)
        else:
            spawn = np.asarray(spawn, dtype=np.float64)
            low, high = self._spawn_ranges.T
            if spawn.shape != (3,) or not np.isfinite(spawn).all() or not ((low <= spawn) & (spawn <= high)).all():
                raise ValueError("diagnostic_spawn must be [x, y, yaw] within the configured spawn ranges")
        self._place_cube(*spawn)
        mujoco.mj_forward(self.model, self.data)
        observation, info = self._state()
        if info["cube_other_contacts"]:
            raise RuntimeError(f"Spawn {observation.tolist()} contacts {info['cube_other_contacts']}")
        self._physics_ticks = 0
        return observation, info

    def _advance_ticks(self, ticks):
        if self._physics_ticks is None or self._physics_ticks >= self._max_ticks:
            raise gym.error.ResetNeeded("Call reset before stepping a new episode")
        ticks = min(ticks, self._max_ticks - self._physics_ticks)
        mujoco.mj_step(self.model, self.data, nstep=ticks)
        mujoco.mj_forward(self.model, self.data)
        self._physics_ticks += ticks
        return self._physics_ticks == self._max_ticks

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Only idle action 0 is available")
        truncated = self._advance_ticks(self._idle_frame_skip)
        observation, info = self._state(end_reason="time_limit" if truncated else "")
        return observation, 0.0, False, truncated, info

    def render_camera(self, camera_name):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        option = mujoco.MjvOption()
        option.geomgroup[4] = 1
        self._renderer.update_scene(self.data, camera=camera_name, scene_option=option)
        return self._renderer.render().copy()

    def render(self):
        return self.render_camera("top_view")

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
