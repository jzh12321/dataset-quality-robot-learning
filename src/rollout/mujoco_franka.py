"""MuJoCo Franka Panda harness that executes 7-D EEF actions.

HYDRA is real-robot data, so there is no simulator that reproduces its kitchen
tasks and no task reward to collect. What this harness measures instead is
whether a policy's commanded EEF trajectory is *executable and demo-like*:

    policy(state) -> action(7) -> EEF target pose -> damped-least-squares IK
                  -> joint targets -> mj_step -> achieved TCP pose

Per step it records the IK residual, joint-limit headroom, and achieved TCP
pose, so `scripts/07_evaluate_rollouts.py` can reduce a rollout to
`{eef_path_mse, joint_limit_violations, ik_residual, action_jerk}` -- a y_i that
varies with subset quality even without task success.

Implementation notes
--------------------
* The menagerie Panda has **no sites** (`nsite == 0`), so the TCP is defined as
  a point offset from the `hand` BODY and its Jacobian comes from `mj_jac`,
  not `mj_jacSite`.
* Names are discovered at load time and errors list what the model actually
  contains, so pointing this at a different Franka MJCF fails loudly rather
  than silently controlling the wrong body.
* Orientation is handled as a rotation vector (axis-angle); `action[3:6]` is
  interpreted in that convention.
* The commanded setpoint is integrated **independently of the achieved pose**.
  Folding deltas into the measured pose instead looks equivalent but is not:
  the position actuators droop a few millimetres under gravity, and each new
  target would then be measured from the already-sagged pose, so the droop
  compounds. Measured directly, a commanded +0.1 m of z came out as -0.023 m.
* `gravity_compensation` (on by default) removes the remaining ~6.7 mm of
  steady-state sag by cancelling the bias torque on the arm DOFs each substep,
  which is what a real Franka's controller does. Measured hold-still drift goes
  from 6.7245 mm to 0.0000 mm. Note that `model.body_gravcomp` does NOT work
  for this -- it is read at compile time, so assigning it after
  `MjModel.from_xml_path` silently does nothing (`qfrc_gravcomp` stays zero).
  Disabling gravity outright would also zero the drift but would make any task
  object you later add to the scene float, so this route is preferred.
"""

from __future__ import annotations

import numpy as np

from src.data import hydra_schema

try:
    import mujoco
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "mujoco is required for rollout: pip install mujoco\n"
        "You also need a Franka MJCF. Easiest: pip install robot_descriptions"
    ) from exc


# Grasp centre of the Panda hand, in the `hand` body frame (metres).
DEFAULT_TCP_OFFSET = (0.0, 0.0, 0.1034)
DEFAULT_ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))


def default_model_path() -> str:
    """Franka MJCF from mujoco_menagerie, via robot_descriptions."""
    try:
        from robot_descriptions import panda_mj_description
    except ImportError as exc:
        raise ImportError(
            "No --model-path given and robot_descriptions is not installed.\n"
            "Either: pip install robot_descriptions\n"
            "Or clone https://github.com/google-deepmind/mujoco_menagerie and pass\n"
            "  --model-path .../franka_emika_panda/scene.xml"
        ) from exc
    return panda_mj_description.MJCF_PATH


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Rotation vector -> 3x3 matrix."""
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, rotvec_to_quaternion(rotvec))
    return matrix.reshape(3, 3)


def rotation_matrix_to_rotvec(matrix: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> rotation vector (axis * angle)."""
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, matrix.reshape(9))
    rotvec = np.zeros(3)
    mujoco.mju_quat2Vel(rotvec, quaternion, 1.0)
    return rotvec


def rotvec_to_quaternion(rotvec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    quaternion = np.zeros(4)
    if angle < 1e-12:
        quaternion[0] = 1.0
        return quaternion
    mujoco.mju_axisAngle2Quat(quaternion, rotvec / angle, angle)
    return quaternion


def compose_rotvec(base: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Apply rotation `delta` on top of `base`, both as rotation vectors."""
    result = np.zeros(4)
    mujoco.mju_mulQuat(result, rotvec_to_quaternion(delta), rotvec_to_quaternion(base))
    out = np.zeros(3)
    mujoco.mju_quat2Vel(out, result, 1.0)
    return out


def orientation_error(target_rotvec: np.ndarray, current_rotvec: np.ndarray):
    """Smallest rotation taking `current` to `target`, as a rotation vector."""
    target_q = rotvec_to_quaternion(target_rotvec)
    current_q = rotvec_to_quaternion(current_rotvec)
    current_conj = np.zeros(4)
    mujoco.mju_negQuat(current_conj, current_q)
    difference = np.zeros(4)
    mujoco.mju_mulQuat(difference, target_q, current_conj)
    error = np.zeros(3)
    mujoco.mju_quat2Vel(error, difference, 1.0)
    return error


class FrankaEEFEnv:
    """Franka Panda driven by 7-D EEF actions: 6-DoF pose command + gripper.

    Parameters
    ----------
    action_mode
        ``"delta"``    -- ``action[:3]`` is a translation increment and
                          ``action[3:6]`` a rotation increment, both scaled by
                          ``pos_scale`` / ``rot_scale``.
        ``"absolute"`` -- ``action[:6]`` is the target TCP pose directly
                          (position in metres, orientation as a rotation vector).
        HYDRA's metadata names the action dims ``motor_0..motor_6`` and does not
        say which convention applies. Run
        ``hydra_loader.describe_action_space`` and set this from the evidence;
        getting it wrong makes every rollout meaningless rather than merely bad.
    """

    def __init__(
        self,
        model_path: str | None = None,
        *,
        action_mode: str = "delta",
        pos_scale: float = 1.0,
        rot_scale: float = 1.0,
        control_hz: float = 10.0,
        eef_body: str = "hand",
        tcp_offset=DEFAULT_TCP_OFFSET,
        arm_joints=DEFAULT_ARM_JOINTS,
        gripper_actuator: str | None = "actuator8",
        ik_damping: float = 1e-3,
        ik_iterations: int = 6,
        max_joint_step: float = 0.15,
        gravity_compensation: bool = True,
        seed: int = 0,
        cup_position_jitter: float = 0.0,
        gripper_mode: str = "binary",
        gripper_closed_width: float = 0.0,
    ):
        if action_mode not in ("delta", "absolute"):
            raise ValueError(
                f"action_mode must be 'delta' or 'absolute', got {action_mode!r}"
            )
        self.action_mode = action_mode
        self.pos_scale = pos_scale
        self.rot_scale = rot_scale
        self.ik_damping = ik_damping
        self.ik_iterations = ik_iterations
        self.max_joint_step = max_joint_step
        self.tcp_offset = np.asarray(tcp_offset, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.cup_position_jitter = float(cup_position_jitter)
        if self.cup_position_jitter < 0.0:
            raise ValueError("cup_position_jitter must be non-negative")
        if gripper_mode not in ("binary", "continuous"):
            raise ValueError(
                f"gripper_mode must be 'binary' or 'continuous', got {gripper_mode!r}")
        self.gripper_mode = gripper_mode
        # 0.0 reproduces the original full-close behaviour exactly.
        self.gripper_closed_width = float(np.clip(
            gripper_closed_width, 0.0, hydra_schema.GRIPPER_MAX_WIDTH))

        self.model_path = model_path or default_model_path()
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.gravity_compensation = gravity_compensation
        self.data = mujoco.MjData(self.model)
        self._vision_renderer = None
        self._vision_render_size = None
        self._main_view_camera = None
        self._wrist_view_camera = None

        self.eef_body_id = self._require(mujoco.mjtObj.mjOBJ_BODY, eef_body, "body")
        self.arm_joint_ids = [
            self._require(mujoco.mjtObj.mjOBJ_JOINT, name, "joint")
            for name in arm_joints
        ]
        self.arm_qpos_adr = np.array(
            [self.model.jnt_qposadr[j] for j in self.arm_joint_ids]
        )
        self.arm_dof_adr = np.array([self.model.jnt_dofadr[j] for j in self.arm_joint_ids])
        self.arm_ranges = np.array([self.model.jnt_range[j] for j in self.arm_joint_ids])

        # Actuator per arm joint, matched through the transmission target.
        self.arm_actuator_ids = [self._actuator_for_joint(j) for j in self.arm_joint_ids]

        self.gripper_actuator_id = None
        if gripper_actuator:
            self.gripper_actuator_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, gripper_actuator
            )
            if self.gripper_actuator_id < 0:
                self.gripper_actuator_id = None  # best effort; rollout still runs

        # Physics steps per control step.
        self.control_hz = control_hz
        self.n_substeps = max(1, int(round((1.0 / control_hz) / self.model.opt.timestep)))
        self._proxy_button_pressed = False
        self._proxy_brew_elapsed = 0.0

        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))

        # Commanded setpoint, integrated independently of the achieved pose.
        self._command_position = np.zeros(3)
        self._command_rotvec = np.zeros(3)

    # -- introspection helpers -------------------------------------------
    def _names(self, kind, count):
        return [mujoco.mj_id2name(self.model, kind, i) for i in range(count)]

    def _require(self, kind, name, label):
        identifier = mujoco.mj_name2id(self.model, kind, name)
        if identifier < 0:
            counts = {
                mujoco.mjtObj.mjOBJ_BODY: self.model.nbody,
                mujoco.mjtObj.mjOBJ_JOINT: self.model.njnt,
                mujoco.mjtObj.mjOBJ_ACTUATOR: self.model.nu,
            }
            available = self._names(kind, counts[kind])
            raise ValueError(
                f"{label} {name!r} not in {self.model_path}. Available: {available}"
            )
        return identifier

    def _actuator_for_joint(self, joint_id: int) -> int:
        for actuator in range(self.model.nu):
            if (
                self.model.actuator_trntype[actuator] == mujoco.mjtTrn.mjTRN_JOINT
                and self.model.actuator_trnid[actuator, 0] == joint_id
            ):
                return actuator
        joint_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        raise ValueError(
            f"No joint actuator drives {joint_name!r}. This harness needs "
            f"position-controlled arm joints; actuators present: "
            f"{self._names(mujoco.mjtObj.mjOBJ_ACTUATOR, self.model.nu)}"
        )

    # -- state ------------------------------------------------------------
    @property
    def arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_adr].copy()

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """(position, rotation vector) of the TCP in world coordinates."""
        rotation = self.data.xmat[self.eef_body_id].reshape(3, 3)
        position = self.data.xpos[self.eef_body_id] + rotation @ self.tcp_offset
        return position.copy(), rotation_matrix_to_rotvec(rotation)

    def joint_limit_margin(self) -> np.ndarray:
        """Distance to the nearest limit per arm joint; negative = violating."""
        qpos = self.arm_qpos
        return np.minimum(qpos - self.arm_ranges[:, 0], self.arm_ranges[:, 1] - qpos)

    def reset(self, qpos: np.ndarray | None = None) -> np.ndarray:
        """Reset to the model's `home` keyframe, or to an explicit arm qpos."""
        mujoco.mj_resetData(self.model, self.data)
        if qpos is None and self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        elif qpos is not None:
            self.data.qpos[self.arm_qpos_adr] = np.asarray(qpos, dtype=float)
        self._jitter_proxy_cup()
        mujoco.mj_forward(self.model, self.data)
        for actuator, address in zip(self.arm_actuator_ids, self.arm_qpos_adr):
            self.data.ctrl[actuator] = self.data.qpos[address]
        self.data.qfrc_applied[:] = 0.0
        self._command_position, self._command_rotvec = self.tcp_pose()
        self._proxy_button_pressed = False
        self._proxy_brew_elapsed = 0.0
        return self.arm_qpos

    def _proxy_cup_qpos_adr(self) -> int:
        """qpos address of the proxy cup's free joint, or -1 when absent."""
        joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                                  "proxy_cup_free")
        return -1 if joint < 0 else int(self.model.jnt_qposadr[joint])

    def _jitter_proxy_cup(self) -> None:
        """Randomize the cup's start position within the configured radius.

        The keyframe pins the cup to one pose, so without this every episode
        presents the object at identical pixels and a vision policy can reach
        the goal by memorizing a constant rather than by perceiving the cup.
        """
        if self.cup_position_jitter <= 0.0:
            return
        address = self._proxy_cup_qpos_adr()
        if address < 0:
            return
        offset = self.rng.uniform(-self.cup_position_jitter,
                                  self.cup_position_jitter, size=2)
        self.data.qpos[address:address + 2] += offset

    def set_proxy_cup_xy(self, x: float, y: float) -> None:
        """Place the cup explicitly; call after reset, before stepping.

        Dataset generation needs reproducible object layouts, so a generator
        can sample positions itself and set them rather than relying on the
        environment's own jitter.
        """
        address = self._proxy_cup_qpos_adr()
        if address < 0:
            raise ValueError("model has no proxy_cup_free joint")
        self.data.qpos[address] = float(x)
        self.data.qpos[address + 1] = float(y)
        mujoco.mj_forward(self.model, self.data)

    def reset_to_hydra_state(self, state: np.ndarray) -> float:
        """Initialize the arm at a recorded HYDRA EEF pose using IK.

        This is a kinematic reset: it places the arm at the episode's initial
        observation without replaying an extra control step. Returns the
        residual from solving that initial pose.
        """
        state = np.asarray(state, dtype=float).reshape(-1)
        if state.size < hydra_schema.STATE_DIM:
            raise ValueError(
                f"expected a {hydra_schema.STATE_DIM}-D HYDRA state, got {state.size}"
            )
        self.reset()
        target_position = hydra_schema.state_position(state)
        target_rotvec = rotation_matrix_to_rotvec(hydra_schema.state_rotation(state))
        # Episode starts may be far from the model keyframe. Match the transfer
        # diagnostic's high-iteration solve rather than the 6-iteration online
        # control budget, then restore that budget for normal rollout steps.
        control_ik_iterations = self.ik_iterations
        try:
            self.ik_iterations = max(control_ik_iterations, 60)
            residual = self._ik_step(target_position, target_rotvec)
        finally:
            self.ik_iterations = control_ik_iterations

        # HYDRA stores total finger width; Panda has two symmetric finger qpos.
        if self.model.nq >= 9:
            half_width = np.clip(hydra_schema.state_gripper_width(state), 0.0, 0.08) / 2.0
            self.data.qpos[7:9] = half_width
        mujoco.mj_forward(self.model, self.data)
        for actuator, address in zip(self.arm_actuator_ids, self.arm_qpos_adr):
            self.data.ctrl[actuator] = self.data.qpos[address]
        if self.gripper_actuator_id is not None:
            low, high = self.model.actuator_ctrlrange[self.gripper_actuator_id]
            width = np.clip(hydra_schema.state_gripper_width(state), 0.0, 0.08)
            self.data.ctrl[self.gripper_actuator_id] = low + (high - low) * width / 0.08
        self._command_position, self._command_rotvec = self.tcp_pose()
        return residual

    # -- control ----------------------------------------------------------
    def _target_pose(self, action: np.ndarray):
        """Advance the commanded setpoint by `action` and return it.

        In delta mode the increment is applied to the previous *command*, not to
        the measured pose -- see the note on gravity droop in the module
        docstring.
        """
        if self.action_mode == "delta":
            self._command_position = (
                self._command_position + np.asarray(action[:3], dtype=float) * self.pos_scale
            )
            self._command_rotvec = compose_rotvec(
                self._command_rotvec, np.asarray(action[3:6], dtype=float) * self.rot_scale
            )
        else:
            self._command_position = np.asarray(action[:3], dtype=float)
            self._command_rotvec = np.asarray(action[3:6], dtype=float)
        return self._command_position.copy(), self._command_rotvec.copy()

    def _ik_step(self, target_position, target_rotvec) -> float:
        """Damped least-squares IK onto the arm joints. Returns final residual."""
        residual = float("nan")
        for _ in range(self.ik_iterations):
            position, rotvec = self.tcp_pose()
            error = np.concatenate(
                [target_position - position, orientation_error(target_rotvec, rotvec)]
            )
            residual = float(np.linalg.norm(error))
            if residual < 1e-6:
                break

            mujoco.mj_jac(
                self.model, self.data, self._jacp, self._jacr,
                position, self.eef_body_id,
            )
            jacobian = np.vstack([self._jacp, self._jacr])[:, self.arm_dof_adr]

            # (JᵀJ + λI)⁻¹ Jᵀ e -- damping keeps this stable near singularities,
            # which an unregularized pseudo-inverse does not.
            lhs = jacobian.T @ jacobian + self.ik_damping * np.eye(len(self.arm_dof_adr))
            delta_q = np.linalg.solve(lhs, jacobian.T @ error)

            largest = np.max(np.abs(delta_q))
            if largest > self.max_joint_step:
                delta_q *= self.max_joint_step / largest

            target_q = np.clip(
                self.arm_qpos + delta_q, self.arm_ranges[:, 0], self.arm_ranges[:, 1]
            )
            self.data.qpos[self.arm_qpos_adr] = target_q
            mujoco.mj_forward(self.model, self.data)
        return residual

    def _set_gripper(self, command: float) -> None:
        """Drive the fingers to a target separation.

        The actuator is a position servo whose ctrl range maps linearly to
        finger separation, so the command sets where the fingers are asked to
        go and the grip force is what the residual position error produces:
        roughly 100 * (target - actual) / 2 newtons.

        ``binary`` mode keeps HYDRA's {0=close, 1=open} convention, because the
        dataset contains only those two values. A closed command drives to
        ``gripper_closed_width`` rather than to zero. Asking for zero
        separation means the error never closes while an object is held, so
        the servo keeps pushing and squeezes it out -- measured on the proxy
        cup as an ejection at 7.9 m/s with the arm stationary. Closing to just
        inside the object's width leaves a bounded error instead, and contact
        and friction still hold the object normally.

        ``continuous`` mode reads the command as a fraction of the maximum
        separation, which is closer to what HYDRA actually records: its
        gripper *state* is a continuous width even though its action is not.
        """
        if self.gripper_actuator_id is None:
            return
        low, high = self.model.actuator_ctrlrange[self.gripper_actuator_id]
        if high <= low:
            low, high = 0.0, 255.0
        if self.gripper_mode == "continuous":
            width = float(np.clip(command, 0.0, 1.0)) * hydra_schema.GRIPPER_MAX_WIDTH
        else:
            width = (hydra_schema.GRIPPER_MAX_WIDTH if command > 0.5
                     else self.gripper_closed_width)
        fraction = float(np.clip(width / hydra_schema.GRIPPER_MAX_WIDTH, 0.0, 1.0))
        self.data.ctrl[self.gripper_actuator_id] = low + fraction * (high - low)

    def gripper_width(self) -> float:
        """Finger separation in metres, matching observation.state[7]."""
        if self.model.nq < 9:
            return 0.0
        return float(self.data.qpos[7] + self.data.qpos[8])

    def proxy_cup_status(self) -> dict | None:
        """Return proxy cup position and distance to its marker, if present."""
        cup_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "proxy_cup")
        goal_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "proxy_cup_goal")
        if cup_id < 0 or goal_id < 0:
            return None
        cup_position = self.data.xpos[cup_id].copy()
        goal_position = self.data.xpos[goal_id].copy()
        distance = float(np.linalg.norm(cup_position[:2] - goal_position[:2]))
        cup_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                                      "proxy_cup_free")
        cup_speed = 0.0
        if cup_joint >= 0:
            dof = self.model.jnt_dofadr[cup_joint]
            cup_speed = float(np.linalg.norm(self.data.qvel[dof:dof + 6]))
        near_table_height = abs(float(cup_position[2]) - 0.30) <= 0.03
        return {
            "cup_position": cup_position.tolist(),
            "goal_position": goal_position.tolist(),
            "goal_distance_xy_m": distance,
            "cup_speed_m_s": cup_speed,
            "cup_in_goal_region": (
                distance <= 0.075 and near_table_height and cup_speed <= 0.10
            ),
        }

    def step_proxy_coffee_task(self, dt: float) -> dict | None:
        """Advance the simple cup-place, button-touch, and brew proxy task."""
        cup = self.proxy_cup_status()
        button_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "proxy_machine_button"
        )
        if cup is None or button_id < 0:
            return None
        tcp_position, _ = self.tcp_pose()
        button_position = self.data.geom_xpos[button_id].copy()
        button_distance = float(np.linalg.norm(tcp_position - button_position))
        if button_distance <= 0.05:
            self._proxy_button_pressed = True
        if self._proxy_button_pressed and cup["cup_in_goal_region"]:
            self._proxy_brew_elapsed += max(0.0, float(dt))
        else:
            self._proxy_brew_elapsed = 0.0
        cup.update(
            button_distance_m=button_distance,
            button_pressed=self._proxy_button_pressed,
            brew_elapsed_s=self._proxy_brew_elapsed,
            brew_complete=self._proxy_brew_elapsed >= 3.0,
            task_success=self._proxy_brew_elapsed >= 3.0,
        )
        return cup

    def hydra_observation(self) -> np.ndarray:
        """Simulator state in HYDRA's observation format, dead dim dropped.

        This is what makes closed-loop rollout possible: every field HYDRA
        records is proprioceptive, so the simulator can supply all of it.
        Layout mirrors `hydra_schema` exactly -- [xyz, roll, pitch, yaw,
        (dead, dropped), gripper width].
        """
        position, rotvec = self.tcp_pose()
        euler = hydra_schema.matrix_to_euler(rotvec_to_matrix(rotvec))
        full = np.concatenate([position, euler, [0.0], [self.gripper_width()]])
        return hydra_schema.policy_observation(full)

    def render_vision_views(self, image_size=(64, 80)) -> tuple[np.ndarray, np.ndarray]:
        """Render overview and wrist RGB views.

        If the MJCF defines ``proxy_wrist_camera``, use it; otherwise fall back
        to a camera that tracks the hand body. Neither is calibrated to HYDRA.
        """
        height, width = (int(image_size[0]), int(image_size[1]))
        if height < 1 or width < 1:
            raise ValueError("image_size dimensions must be positive")
        if self._vision_renderer is None or self._vision_render_size != (height, width):
            if self._vision_renderer is not None:
                self._vision_renderer.close()
            self._vision_renderer = mujoco.Renderer(
                self.model, height=height, width=width
            )
            self._vision_render_size = (height, width)

            main = mujoco.MjvCamera()
            main.type = mujoco.mjtCamera.mjCAMERA_FREE
            main.lookat[:] = (0.38, 0.0, 0.36)
            main.distance = 1.35
            main.azimuth = 135.0
            main.elevation = -25.0
            self._main_view_camera = main

            wrist = mujoco.MjvCamera()
            wrist_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, "proxy_wrist_camera"
            )
            if wrist_id >= 0:
                wrist.type = mujoco.mjtCamera.mjCAMERA_FIXED
                wrist.fixedcamid = wrist_id
            else:
                wrist.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                wrist.trackbodyid = self.eef_body_id
                wrist.distance = 0.42
                wrist.azimuth = 180.0
                wrist.elevation = -15.0
            self._wrist_view_camera = wrist

        self._vision_renderer.update_scene(self.data, camera=self._main_view_camera)
        main_image = self._vision_renderer.render()
        self._vision_renderer.update_scene(self.data, camera=self._wrist_view_camera)
        wrist_image = self._vision_renderer.render()
        return main_image, wrist_image

    def close(self) -> None:
        """Release optional offscreen rendering resources."""
        if self._vision_renderer is not None:
            self._vision_renderer.close()
            self._vision_renderer = None
            self._vision_render_size = None

    def step_pose_delta(self, delta_position, relative_rotation, gripper) -> dict:
        """Advance the command by a position delta and a relative rotation.

        This is the path the BC policy uses. Orientation arrives as a rotation
        matrix rather than Euler angles so the +/-pi roll seam cannot corrupt
        it -- see `hydra_schema`.
        """
        target_position = self._command_position + np.asarray(delta_position, dtype=float)
        target_rotation = np.asarray(relative_rotation, dtype=float) @ rotvec_to_matrix(
            self._command_rotvec
        )
        return self.step_pose_absolute(target_position, target_rotation, gripper)

    def step_pose_absolute(self, position, rotation, gripper=None) -> dict:
        """Drive to an absolute TCP pose given as (position, rotation matrix)."""
        rotvec = rotation_matrix_to_rotvec(np.asarray(rotation, dtype=float))
        action = np.concatenate([np.asarray(position, dtype=float), rotvec, [0.0]])
        previous_mode, self.action_mode = self.action_mode, "absolute"
        try:
            info = self.step(action, gripper=gripper)
        finally:
            self.action_mode = previous_mode
        return info

    def step(self, action: np.ndarray, gripper: float | None = None) -> dict:
        """Execute one 7-D EEF action and return per-step diagnostics."""
        action = np.asarray(action, dtype=float).reshape(-1)
        if action.shape[0] < 6:
            raise ValueError(f"expected a 7-D action, got shape {action.shape}")

        target_position, target_rotvec = self._target_pose(action)

        # Solve IK kinematically, then drive the position actuators there so the
        # reported pose is the one physics actually achieved, not the IK guess.
        qpos_before = self.arm_qpos
        residual = self._ik_step(target_position, target_rotvec)
        commanded_q = self.arm_qpos
        self.data.qpos[self.arm_qpos_adr] = qpos_before
        mujoco.mj_forward(self.model, self.data)

        for actuator, value in zip(self.arm_actuator_ids, commanded_q):
            self.data.ctrl[actuator] = value
        if gripper is not None:
            self._set_gripper(gripper)
        elif self.gripper_actuator_id is not None and action.shape[0] >= 7:
            self._set_gripper(action[6])

        for _ in range(self.n_substeps):
            if self.gravity_compensation:
                # Cancel the configuration-dependent bias torque on the arm, the
                # way a Franka's own controller does. Recomputed every substep
                # because the bias depends on the current configuration.
                self.data.qfrc_applied[self.arm_dof_adr] = self.data.qfrc_bias[
                    self.arm_dof_adr
                ]
            mujoco.mj_step(self.model, self.data)

        achieved_position, achieved_rotvec = self.tcp_pose()
        margin = self.joint_limit_margin()
        return {
            "tcp_position": achieved_position,
            "tcp_rotvec": achieved_rotvec,
            "target_position": target_position,
            "target_rotvec": target_rotvec,
            "arm_qpos": self.arm_qpos,
            "ik_residual": residual,
            "tracking_error": float(np.linalg.norm(target_position - achieved_position)),
            "joint_limit_margin": margin,
            "joint_limit_violated": bool(np.any(margin < 0.0)),
            "gripper_width": self.gripper_width(),
            "unstable": bool(not np.all(np.isfinite(self.data.qpos))),
        }
