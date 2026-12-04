"""Local actuator and contact probes for the Pick-and-place simulator."""

import mujoco
import numpy as np

from .env import ROBOT_JOINTS


class DiagnosticControl:
    """Scripted test commands kept outside the Gym policy action space."""

    def __init__(self, env, *, on_tick=None):
        self.env = env
        self.model, self.data = env.model, env.data
        self.on_tick = on_tick
        self.eef_site = self.model.site("gripperframe").id
        self.jaw_body = {
            "fixed": self.model.body("gripper").id,
            "moving": self.model.body("moving_jaw_so101_v1").id,
        }
        self.jaw_geom = {
            self.model.geom(i).id: side
            for i in range(self.model.ngeom)
            for side in self.jaw_body
            if self.model.geom(i).name.startswith(f"{side}_jaw_collision_")
            and self.model.geom_bodyid[i] == self.jaw_body[side]
        }
        base_body = self.model.body("base").id
        self.robot_bodies = {
            i for i in range(self.model.nbody) if self.model.body_rootid[i] == base_body
        }
        self._ik_data = mujoco.MjData(self.model)
        arm_joints = [self.model.joint(name) for name in ROBOT_JOINTS[:3]]
        self._arm_qpos = [int(joint.qposadr[0]) for joint in arm_joints]
        self._arm_dof = [int(joint.dofadr[0]) for joint in arm_joints]
        self._arm_act = [self.model.actuator(name).id for name in ROBOT_JOINTS[:3]]
        self._arm_limits = np.asarray([joint.range for joint in arm_joints])

    def _set_joint_target(self, name, angle):
        actuator = self.model.actuator(name)
        low, high = actuator.ctrlrange
        if not np.isfinite(angle) or not low <= angle <= high:
            raise ValueError(f"{name} target {angle} is outside [{low}, {high}] rad")
        self.data.ctrl[actuator.id] = angle

    def set_gripper(self, angle):
        self._set_joint_target("gripper", angle)

    def gripper_state(self):
        return (
            float(self.data.actuator("gripper").ctrl[0]),
            float(self.data.joint("gripper").qpos[0]),
        )

    def set_wrist(self, flex, roll):
        self._set_joint_target("wrist_flex", flex)
        self._set_joint_target("wrist_roll", roll)

    def eef_position(self):
        return self.env._world_to_base(self.data.site_xpos[self.eef_site])

    def eef_rotation(self):
        return self.env._base_rotation().T @ self.data.site_xmat[self.eef_site].reshape(3, 3)

    def solve_position_ik(
        self, target_xyz, wrist=None, *, arm_seed=None, arm_limits=None,
        iterations=80, damping=0.015, tolerance_m=1e-5,
    ):
        """Solve three arm hinges using the Push damped position Jacobian."""
        scratch = self._ik_data
        scratch.qpos[:] = self.data.qpos
        scratch.qvel[:] = 0.0
        if arm_seed is not None:
            scratch.qpos[self._arm_qpos] = arm_seed
        if wrist is None:
            wrist = [self.data.actuator(name).ctrl[0] for name in ROBOT_JOINTS[3:5]]
        for name, angle in zip(ROBOT_JOINTS[3:5], wrist):
            scratch.joint(name).qpos[0] = angle
        target = self.env._base_to_world(np.asarray(target_xyz, dtype=np.float64))
        jacobian = np.zeros((3, self.model.nv))
        limits = self._arm_limits if arm_limits is None else arm_limits
        damping_matrix = damping ** 2 * np.eye(3)
        for _ in range(iterations):
            mujoco.mj_kinematics(self.model, scratch)
            mujoco.mj_comPos(self.model, scratch)
            error = target - scratch.site_xpos[self.eef_site]
            if np.linalg.norm(error) < tolerance_m:
                break
            mujoco.mj_jacSite(self.model, scratch, jacobian, None, self.eef_site)
            reduced = jacobian[:, self._arm_dof]
            delta = reduced.T @ np.linalg.solve(reduced @ reduced.T + damping_matrix, error)
            current = scratch.qpos[self._arm_qpos]
            candidate = np.clip(
                current + np.clip(delta, -0.12, 0.12),
                limits[:, 0], limits[:, 1],
            )
            # A clipped fixed point produces the same residual on subsequent iterations.
            if np.array_equal(candidate, current):
                break
            scratch.qpos[self._arm_qpos] = candidate
        mujoco.mj_kinematics(self.model, scratch)
        residual = float(np.linalg.norm(target - scratch.site_xpos[self.eef_site]))
        rotation = self.env._base_rotation().T @ scratch.site_xmat[self.eef_site].reshape(3, 3)
        return scratch.qpos[self._arm_qpos].copy(), residual, rotation

    def set_eef_target(self, target_xyz):
        if np.shape(target_xyz) != (3,) or not np.isfinite(target_xyz).all():
            raise ValueError("EEF target must be a finite base_link XYZ")
        joints, residual, _ = self.solve_position_ik(target_xyz)
        accepted = residual <= 0.001
        if accepted:
            self.data.ctrl[self._arm_act] = joints
        return accepted, residual

    def advance(self, seconds):
        ticks = round(seconds / self.model.opt.timestep)
        if ticks < 1 or not np.isclose(ticks * self.model.opt.timestep, seconds, rtol=0, atol=1e-9):
            raise ValueError("Diagnostic duration must be a positive whole number of physics ticks")
        if self.on_tick is None:
            return self.env._advance_ticks(ticks)
        for _ in range(ticks):
            truncated = self.env._advance_ticks(1)
            if self.on_tick() or truncated:
                return truncated
        return False

    def cube_geometry(self):
        cube = self.env._cube
        position = self.env._world_to_base(self.data.geom_xpos[cube])
        rotation = self.env._base_rotation().T @ self.data.geom_xmat[cube].reshape(3, 3)
        bottom = position[2] - np.abs(rotation[2]) @ self.model.geom_size[cube]
        return position, float(bottom)

    def _geom_label(self, geom):
        """Robot collision meshes are unnamed, so report the body that owns them."""
        name = self.model.geom(geom).name
        return name or f"body:{self.model.body(self.model.geom_bodyid[geom]).name}"

    def contacts(self):
        """Return active contact forces and collision geom pairs at this sample."""
        cube, floor = self.env._cube, self.env._floor
        result = {"fixed_n": 0.0, "moving_n": 0.0, "floor_n": 0.0, "robot_cube_contact": False,
                  "fixed_geoms": set(), "moving_geoms": set(), "interference": set()}
        force = np.zeros(6)
        for i, contact in enumerate(self.data.contact):
            if contact.efc_address < 0:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, force)
            if force[0] <= 0:
                continue
            first, second = int(contact.geom1), int(contact.geom2)
            pair = (first, second)
            if cube in pair:
                other = second if first == cube else first
                result["robot_cube_contact"] |= self.model.geom_bodyid[other] in self.robot_bodies
                if other == floor:
                    result["floor_n"] += force[0]
                    continue
                side = self.jaw_geom.get(other)
                if side:
                    result[f"{side}_n"] += force[0]
                    result[f"{side}_geoms"].add(self.model.geom(other).name)
                    continue
            if cube in pair or any(self.model.geom_bodyid[g] in self.robot_bodies for g in pair):
                result["interference"].add(tuple(sorted(self._geom_label(g) for g in pair)))
        return result


class JawGapGauge:
    """Two material points on the opposing collision surfaces, in metres."""

    def __init__(self, control):
        self.control = control
        self._reference = {}
        self.geom_names = {}
        site = control.eef_site
        data, model = control.data, control.model
        origin = data.site_xpos[site]
        rotation = data.site_xmat[site].reshape(3, 3)
        hits = {"fixed": [], "moving": []}
        # The gauge line is 6 mm behind the TCP in X and on the jaw midline in Y.
        for geom, side in control.jaw_geom.items():
            mesh = model.geom_dataid[geom]
            vertex = model.mesh_vertadr[mesh]
            first = model.mesh_faceadr[mesh]
            count = model.mesh_facenum[mesh]
            triangles = model.mesh_vert[vertex + model.mesh_face[first:first + count]]
            geom_rotation = data.geom_xmat[geom].reshape(3, 3)
            local = (triangles @ geom_rotation.T + data.geom_xpos[geom] - origin) @ rotation
            shifted = local[:, :, :2] - [-0.006, 0.0]
            a, b, c = shifted.transpose(1, 0, 2)
            weight = np.stack((
                b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0],
                c[:, 0] * a[:, 1] - c[:, 1] * a[:, 0],
                a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
            ), axis=1)
            denominator = weight.sum(axis=1)
            valid = np.abs(denominator) > 1e-12
            barycentric = weight[valid] / denominator[valid, None]
            inside = (barycentric >= -1e-7).all(axis=1)
            z = np.sum(barycentric[inside] * local[valid][inside, :, 2], axis=1)
            hits[side].extend((float(value), geom) for value in z)
        for side, choose in (("fixed", max), ("moving", min)):
            if not hits[side]:
                raise ValueError("Jaw gauge requires an opening where both surfaces cross the line")
            z, geom = choose(hits[side])
            world = origin + rotation @ [-0.006, 0.0, z]
            body = control.jaw_body[side]
            self._reference[side] = data.xmat[body].reshape(3, 3).T @ (world - data.xpos[body])
            self.geom_names[side] = model.geom(geom).name

    def measure(self):
        data = self.control.data
        points = []
        for side, point in self._reference.items():
            body = self.control.jaw_body[side]
            points.append(data.xpos[body] + data.xmat[body].reshape(3, 3) @ point)
        delta = points[1] - points[0]
        axis = data.site_xmat[self.control.eef_site].reshape(3, 3)[:, 2]
        return float(np.linalg.norm(delta)), float(axis @ delta)
