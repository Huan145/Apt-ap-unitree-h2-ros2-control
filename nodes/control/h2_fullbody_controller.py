#!/usr/bin/env python3
"""
h2_fullbody_controller.py

H2 humanoid locomotion policy controller, adapted from NVIDIA's reference
h1_fullbody_controller.py (IsaacSim-ros_workspaces repo) to H2's specific
joint configuration, confirmed against env.yaml from the h2_flat training run.

Key architectural differences from the earlier h2_rl_policy_node.py:
  - Message-driven control (TimeSynchronizer on joint_states + imu), not a
    wall-clock ROS2 timer. Control cadence is tied to the sim's own physics
    step rate via a decimation counter, matching Isaac Lab's decimation=4
    exactly, regardless of wall-clock/rendering load.
  - use_sim_time=True -- all timing uses Isaac Sim's /clock, not wall time.
  - Uses an IMU sensor on the pelvis for angular velocity + orientation
    (gravity projection), and integrates linear acceleration for linear
    velocity -- NOT an odometry node.

HEAD COMMAND (policies trained with the head_cmd input: 106 inputs, found automatically):
  - The policy moves the head itself; head_cmd (last input) tells it where. At start and after
    Stop/Play the command starts at the MEASURED head angle (no snap), then slews at head_rate
    rad/s to the latest /head_pitch_cmd, clamped to the trained HEAD_CMD_MIN..HEAD_CMD_MAX
    (0 = straight, 0.61 = 35 deg down). It holds its last value: no timeout, no release.
    ros2 topic pub --once /head_pitch_cmd std_msgs/msg/Float64 "{data: 0.61}"   # camera down
    ros2 topic pub --once /head_pitch_cmd std_msgs/msg/Float64 "{data: 0.0}"    # straight
  - policy_io.json next to the policy (--io), when it describes a policy with the same number of
    inputs, is checked against this file's joint order, default pose, action scale and inputs.

HEAD PITCH OVERRIDE (older policies, 105 inputs):
  - Subscribes to std_msgs/Float64 on `head_pitch_cmd` (radians, joint angle).
  - While commands arrive, head_pitch_joint is overridden: the head slews
    toward the target at `head_rate` rad/s, clamped to
    [head_pitch_min, head_pitch_max]. All other joints stay policy-driven.
  - The override is written back INTO the policy's action vector, so the
    policy's last_action observation stays consistent with what was actually
    commanded.
  - Release: send NaN, or stop publishing for `head_cmd_timeout` s. The head
    then slews back to its default angle and control returns to the policy.
  - Override starts from the MEASURED head angle, so there is no jump.

Also new: on a backwards time jump (Isaac Stop -> Play while this node
keeps running), integrator / last action / head override are reset.

STANDBY (--standby, with h2_control_mux.py): runs no policy step and commands nothing until the mux reports
--mode-name (default "walk") on /control_mode_active (latched). Then it takes over with a fresh state, as at a
training episode start: last action 0, base velocity 0, cmd_vel 0, head command at the measured angle. Any other
mode -> standby again.
  python3 h2_fullbody_controller.py --standby --ros-args -r joint_command:=/joint_command_walk

Confirmed against env.yaml (h2_flat, 2026-05-25_09-21-25 run):
  - sim.dt = 0.005, decimation = 4  -> policy runs at 50Hz, physics at 200Hz
  - actions.joint_pos: scale=0.5, offset=0.0, use_default_offset=True, joints=".*"
  - observations.policy: base_lin_vel, base_ang_vel, projected_gravity,
    velocity_commands, joint_pos_rel, joint_vel_rel, last_action
    -- ALL have scale=null, clip=null (no hidden scaling anywhere)
  - init_state.joint_pos defaults (see DEFAULT_JOINT_POS; arm values updated to the
    arms-down walking training, Nov 2026)

Run (start BEFORE pressing Play in Isaac Sim):
  python3 h2_fullbody_controller.py [--policy policy.pt] [--io policy_io.json]
  # optional ROS params:
  #   --ros-args -p head_pitch_min:=-0.5 -p head_pitch_max:=0.5 \
  #              -p head_rate:=0.5 -p head_cmd_timeout:=1.0

Quick head test (robot standing):
  ros2 topic pub -r 20 /head_pitch_cmd std_msgs/msg/Float64 "{data: 0.3}"
  -> check which way the head moves; Ctrl-C -> head returns after timeout.
"""

import argparse
import io
import json
import math
import os
import numpy as np
import rclpy
import torch
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState, Imu
from std_msgs.msg import Float64, String
from message_filters import Subscriber, TimeSynchronizer


# ============================================================================
# CONFIG
# ============================================================================

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MODELS_DIR = os.path.join(_REPO_ROOT, "models/h2_walking")

_parser = argparse.ArgumentParser()
_parser.add_argument("--policy", default="policy.pt",
                     help="policy filename inside models/ (default: policy.pt)")
_parser.add_argument("--io", default="policy_io.json",
                     help="export_policy_io.py output inside models/, checked when present (default: policy_io.json)")
_parser.add_argument("--standby", action="store_true",
                     help="command nothing until --mode-name is on --mode-topic (h2_control_mux.py)")
_parser.add_argument("--mode-name", default="walk", help="the mux mode that gives this node control")
_parser.add_argument("--mode-topic", default="/control_mode_active", help="latched std_msgs/String from the mux")
_args, _ = _parser.parse_known_args()
POLICY_PATH = os.path.join(_MODELS_DIR, _args.policy)
IO_PATH = os.path.join(_MODELS_DIR, _args.io)
ACTION_SCALE = 0.5   # confirmed: actions.joint_pos.scale in env.yaml
DECIMATION = 4       # confirmed: env.yaml decimation (policy runs every 4th tick)
SIM_DT = 0.005       # confirmed: env.yaml sim.dt
POLICY_DT = SIM_DT * DECIMATION   # 0.02 s
NUM_JOINTS = 31

JOINT_NAMES = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "head_pitch_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint", "head_yaw_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]

# Must equal init_state.joint_pos of the training run that produced the loaded policy.pt:
# observations use (q - default) and commands are default + 0.5 * action.
# Arms-down defaults (flat_env_cfg.py, Nov 2026 walking). Policies trained before that used
# shoulder pitch 0.28, shoulder roll +-0.16, elbow 0.52 - with those, arms stay bent forward.
DEFAULT_JOINT_POS = {
    "left_hip_pitch_joint": -0.2, "right_hip_pitch_joint": -0.2, "waist_yaw_joint": 0.0,
    "left_hip_roll_joint": 0.0, "right_hip_roll_joint": 0.0, "waist_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0, "right_hip_yaw_joint": 0.0, "waist_pitch_joint": 0.0,
    "left_knee_joint": 0.42, "right_knee_joint": 0.42, "head_pitch_joint": 0.0,
    "left_shoulder_pitch_joint": 0.0, "right_shoulder_pitch_joint": 0.0,
    "left_ankle_roll_joint": 0.0, "right_ankle_roll_joint": 0.0, "head_yaw_joint": 0.0,
    "left_shoulder_roll_joint": 0.15, "right_shoulder_roll_joint": -0.15,
    "left_ankle_pitch_joint": -0.23, "right_ankle_pitch_joint": -0.23,
    "left_shoulder_yaw_joint": 0.0, "right_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.5, "right_elbow_joint": 1.5,
    "left_wrist_roll_joint": 0.0, "right_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0, "right_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0, "right_wrist_yaw_joint": 0.0,
}

HEAD_PITCH_JOINT = "head_pitch_joint"
HEAD_CMD_MIN, HEAD_CMD_MAX = 0.0, 0.61   # trained head_cmd range (mdp/head_command.py, = h2_balance)

OBS_DIM = 3 + 3 + 3 + 3 + NUM_JOINTS + NUM_JOINTS + NUM_JOINTS  # 105; head_cmd policies: + 1
OBS_TERMS = ["base_lin_vel", "base_ang_vel", "projected_gravity", "velocity_commands",
             "joint_pos", "joint_vel", "actions"]  # env.yaml policy group order; head_cmd policies add "head_cmd"


# ============================================================================
# Node
# ============================================================================

class H2FullbodyController(Node):
    """Fullbody controller for the H2 humanoid, with external head-pitch override."""

    def __init__(self):
        super().__init__('h2_fullbody_controller')

        self.declare_parameter('policy_path', POLICY_PATH)
        self.set_parameters(
            [rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)]
        )

        # head override params
        self.declare_parameter('head_pitch_topic', 'head_pitch_cmd')
        self.declare_parameter('head_pitch_min', -0.5)   # rad — CHECK H2 URDF limits
        self.declare_parameter('head_pitch_max', 0.5)    # rad — CHECK H2 URDF limits
        self.declare_parameter('head_rate', 0.5)         # rad/s slew limit
        self.declare_parameter('head_cmd_timeout', 1.0)  # s sim time -> release

        self._logger = self.get_logger()

        self.joint_names = JOINT_NAMES
        self.default_pos = np.array([DEFAULT_JOINT_POS[j] for j in JOINT_NAMES], dtype=np.float64)

        # --- state (initialized before any subscription is created) ---
        self._joint_command = JointState()
        self._cmd_vel = Twist()
        self._action_scale = ACTION_SCALE
        self._previous_action = np.zeros(NUM_JOINTS)
        self._policy_counter = 0
        self._decimation = DECIMATION
        self._last_tick_time = self.get_clock().now().nanoseconds * 1e-9
        self._lin_vel_b = np.zeros(3)
        self._dt = 0.0
        self.action = np.zeros(NUM_JOINTS)

        # --- head override state ---
        g = lambda n: self.get_parameter(n).value
        self._head_idx = JOINT_NAMES.index(HEAD_PITCH_JOINT)
        self._head_min = float(g('head_pitch_min'))
        self._head_max = float(g('head_pitch_max'))
        self._head_rate = float(g('head_rate'))
        self._head_timeout = float(g('head_cmd_timeout'))
        self._head_override = False     # True while we own head_pitch_joint
        self._head_target = None        # latest requested angle (None = release)
        self._head_cur = 0.0            # angle currently commanded by override
        self._head_last_msg = None      # rclpy Time of last valid command
        self._head_meas = float(self.default_pos[self._head_idx])  # measured
        self._head_releasing_logged = False
        self._head_cmd = 0.0            # head_cmd policies: commanded head pitch (policy input), slewed
        self._head_goal = None          # head_cmd policies: latest /head_pitch_cmd (None = hold)
        self._head_need_init = True     # head_cmd policies: start the command at the measured angle

        self._active = not _args.standby   # STANDBY (--standby): no policy steps, no commands until selected

        # --- ROS interfaces ---
        sim_qos_profile = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
            durability=rclpy.qos.DurabilityPolicy.VOLATILE,
            history=rclpy.qos.HistoryPolicy.KEEP_ALL,
        )

        self._cmd_vel_subscription = self.create_subscription(
            Twist, 'cmd_vel', self._cmd_vel_callback, qos_profile=10)

        self._head_subscription = self.create_subscription(
            Float64, g('head_pitch_topic'), self._head_callback, qos_profile=10)

        if _args.standby:   # STANDBY: no policy steps, no commands until h2_control_mux.py selects this mode
            self.create_subscription(String, _args.mode_topic, self._mode_callback, rclpy.qos.QoSProfile(
                depth=1, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
                durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL))
            self._logger.info(f"STANDBY until '{_args.mode_name}' on {_args.mode_topic}")

        self._joint_publisher = self.create_publisher(
            JointState, 'joint_command', qos_profile=sim_qos_profile)

        self._imu_sub_filter = Subscriber(self, Imu, 'imu', qos_profile=sim_qos_profile)
        self._joint_states_sub_filter = Subscriber(self, JointState, 'joint_states', qos_profile=sim_qos_profile)

        queue_size = 10
        subscribers = [self._joint_states_sub_filter, self._imu_sub_filter]
        self.sync = TimeSynchronizer(subscribers, queue_size)
        self.sync.registerCallback(self._tick)

        self.policy_path = self.get_parameter('policy_path').value
        self.load_policy()
        self._obs_dim = self._policy_input_dim()
        self._head_cmd_mode = self._obs_dim == OBS_DIM + 1
        self._check_policy_io(IO_PATH)

        self._logger.info(
            f"Initializing H2FullbodyController: obs_dim={self._obs_dim}, "
            f"action_dim={NUM_JOINTS}, decimation={self._decimation} | "
            + (f"head command on '{g('head_pitch_topic')}' [{HEAD_CMD_MIN:+.2f},{HEAD_CMD_MAX:+.2f}] rad, "
               f"rate {self._head_rate} rad/s, starts at the measured angle" if self._head_cmd_mode else
               f"head override on '{g('head_pitch_topic')}' "
               f"range [{self._head_min:+.2f},{self._head_max:+.2f}] rad, "
               f"rate {self._head_rate} rad/s, timeout {self._head_timeout}s")
        )

    # ------------------------------------------------------------------ inputs

    def _cmd_vel_callback(self, msg):
        self._cmd_vel = msg

    def _mode_callback(self, msg: String):
        """STANDBY: own mode -> take control with a fresh state (as at a training episode start); else standby."""
        want = msg.data.strip().lower() == _args.mode_name
        if want and not self._active:
            self._reset_state()
            self._last_tick_time = self.get_clock().now().nanoseconds * 1e-9   # no dt across the standby
            self._cmd_vel = Twist()            # a takeover starts standing; the navigators send their own commands
            self._active = True
            self._logger.info("[MODE] walking policy TAKES CONTROL (fresh state)")
        elif not want and self._active:
            self._active = False
            self._logger.info(f"[MODE] '{msg.data}' -> STANDBY (no policy steps, not commanding)")

    def _head_callback(self, msg: Float64):
        v = float(msg.data)
        if self._head_cmd_mode:                      # new goal for the head command (held; NaN ignored)
            if math.isfinite(v):
                goal = float(np.clip(v, HEAD_CMD_MIN, HEAD_CMD_MAX))
                if self._head_goal is None or abs(goal - self._head_goal) > 1e-3:
                    self._logger.info(f"[HEAD] command -> {goal:+.3f} rad" + ("" if goal == v else f" (asked {v:+.3f})"))
                self._head_goal = goal
            return
        if not math.isfinite(v):
            # explicit release request
            if self._head_override and self._head_target is not None:
                self._logger.info("[HEAD] release requested -> returning to default")
            self._head_target = None
            return
        self._head_target = float(np.clip(v, self._head_min, self._head_max))
        self._head_last_msg = self.get_clock().now()
        self._head_releasing_logged = False
        if not self._head_override:
            self._head_override = True
            self._head_cur = self._head_meas   # start from where the head IS
            self._logger.info(
                f"[HEAD] override engaged: from {self._head_cur:+.3f} "
                f"toward {self._head_target:+.3f} rad")

    # ------------------------------------------------------------------ head

    def _update_head_cmd(self):
        """head_cmd policies, once per policy step: start at the measured angle, then slew to the goal."""
        if self._head_need_init:
            self._head_cmd = float(np.clip(self._head_meas, HEAD_CMD_MIN, HEAD_CMD_MAX))
            self._head_need_init = False
            self._logger.info(f"[HEAD] command starts at the measured {self._head_cmd:+.3f} rad")
        if self._head_goal is not None:
            step = self._head_rate * POLICY_DT
            self._head_cmd += float(np.clip(self._head_goal - self._head_cmd, -step, step))
        return self._head_cmd

    def _update_head(self):
        """Advance the head override by one policy step.
        Returns the head angle to command, or None if the policy owns the head."""
        if not self._head_override:
            return None

        default = float(self.default_pos[self._head_idx])
        stale = self._head_target is None or self._head_last_msg is None
        if not stale:
            age = (self.get_clock().now() - self._head_last_msg).nanoseconds * 1e-9
            stale = age > self._head_timeout

        if stale and not self._head_releasing_logged:
            self._logger.info("[HEAD] no command (timeout/release) -> slewing to default")
            self._head_releasing_logged = True

        goal = default if stale else self._head_target
        step = self._head_rate * POLICY_DT
        self._head_cur += float(np.clip(goal - self._head_cur, -step, step))

        if stale and abs(self._head_cur - default) < 1e-3:
            self._head_override = False
            self._head_target = None
            self._logger.info("[HEAD] override released -> policy controls head")
            return None
        return self._head_cur

    # ------------------------------------------------------------------ main loop

    def _reset_state(self):
        self._lin_vel_b = np.zeros(3)
        self._previous_action = np.zeros(NUM_JOINTS)
        self.action = np.zeros(NUM_JOINTS)
        self._policy_counter = 0
        self._head_override = False
        self._head_target = None
        self._head_last_msg = None
        self._head_need_init = True
        self._head_goal = None

    def _tick(self, joint_state: JointState, imu: Imu):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now < self._last_tick_time:
            self._logger.error(f'{self._get_stamp_prefix()} Time jumped backwards. Resetting.')
            self._reset_state()
            self._last_tick_time = now

        self._dt = (now - self._last_tick_time)
        self._last_tick_time = now
        if not self._active:                      # STANDBY: the clock is followed, nothing is commanded
            return

        self.forward(joint_state, imu)

        self._joint_command.header.stamp = self.get_clock().now().to_msg()
        self._joint_command.name = self.joint_names

        action_pos = self.default_pos + self.action * self._action_scale
        self._joint_command.position = action_pos.tolist()
        self._joint_command.velocity = np.zeros(len(self.joint_names)).tolist()
        self._joint_command.effort = np.zeros(len(self.joint_names)).tolist()
        self._joint_publisher.publish(self._joint_command)

    def _compute_observation(self, joint_state: JointState, imu: Imu):
        quat_I = imu.orientation
        quat_array = np.array([quat_I.w, quat_I.x, quat_I.y, quat_I.z])
        R_BI = self.quat_to_rot_matrix(quat_array).T

        lin_acc_b = np.array([
            imu.linear_acceleration.x,
            imu.linear_acceleration.y,
            imu.linear_acceleration.z,
        ])
        # Naive integration -- drifts over long runs, matches the reference
        # H1 implementation.
        self._lin_vel_b = lin_acc_b * self._dt + self._lin_vel_b

        ang_vel_b = np.array([
            imu.angular_velocity.x,
            imu.angular_velocity.y,
            imu.angular_velocity.z,
        ])

        gravity_b = np.matmul(R_BI, np.array([0.0, 0.0, -1.0]))

        obs = np.zeros(self._obs_dim)   # head_cmd policies: last entry set in forward()
        obs[0:3] = self._lin_vel_b
        obs[3:6] = ang_vel_b
        obs[6:9] = gravity_b

        cmd_vel = [self._cmd_vel.linear.x, self._cmd_vel.linear.y, self._cmd_vel.angular.z]
        obs[9:12] = np.array(cmd_vel)

        current_joint_pos = np.zeros(NUM_JOINTS)
        current_joint_vel = np.zeros(NUM_JOINTS)
        for i, name in enumerate(self.joint_names):
            if name in joint_state.name:
                idx = joint_state.name.index(name)
                current_joint_pos[i] = joint_state.position[idx]
                current_joint_vel[i] = joint_state.velocity[idx]

        self._head_meas = float(current_joint_pos[self._head_idx])

        obs[12:12 + NUM_JOINTS] = current_joint_pos - self.default_pos
        obs[12 + NUM_JOINTS:12 + 2 * NUM_JOINTS] = current_joint_vel
        obs[12 + 2 * NUM_JOINTS:12 + 3 * NUM_JOINTS] = self._previous_action

        return obs

    def _compute_action(self, obs):
        with torch.no_grad():
            obs_t = torch.from_numpy(obs).view(1, -1).float()
            action = self.policy(obs_t).detach().view(-1).numpy()
        return action

    def forward(self, joint_state: JointState, imu: Imu):
        obs = self._compute_observation(joint_state, imu)
        if self._policy_counter % self._decimation == 0:
            if self._head_cmd_mode:
                obs[-1] = self._update_head_cmd()
            self.action = self._compute_action(obs)
            head = None if self._head_cmd_mode else self._update_head()
            if head is not None:
                # Express the override in the policy's action space so that
                # default_pos + action*scale == head, and last_action obs
                # reflects what was really commanded.
                self.action[self._head_idx] = (
                    (head - self.default_pos[self._head_idx]) / self._action_scale)
            self._previous_action = self.action.copy()
        self._policy_counter += 1

    # ------------------------------------------------------------------ utils

    def quat_to_rot_matrix(self, quat: np.ndarray) -> np.ndarray:
        q = np.array(quat, dtype=np.float64, copy=True)
        nq = np.dot(q, q)
        if nq < 1e-10:
            return np.identity(3)
        q *= np.sqrt(2.0 / nq)
        q = np.outer(q, q)
        return np.array(
            (
                (1.0 - q[2, 2] - q[3, 3], q[1, 2] - q[3, 0], q[1, 3] + q[2, 0]),
                (q[1, 2] + q[3, 0], 1.0 - q[1, 1] - q[3, 3], q[2, 3] - q[1, 0]),
                (q[1, 3] - q[2, 0], q[2, 3] + q[1, 0], 1.0 - q[1, 1] - q[2, 2]),
            ),
            dtype=np.float64,
        )

    def load_policy(self):
        with open(self.policy_path, 'rb') as f:
            buffer = io.BytesIO(f.read())
        self.policy = torch.jit.load(buffer)

    def _policy_input_dim(self):
        """OBS_DIM + 1 (head_cmd policy) or OBS_DIM, found by trying both."""
        for n in (OBS_DIM + 1, OBS_DIM):
            try:
                with torch.no_grad():
                    self.policy(torch.zeros(1, n))
                return n
            except Exception:
                continue
        raise RuntimeError(f"{self.policy_path} takes neither {OBS_DIM} nor {OBS_DIM + 1} inputs")

    def _check_policy_io(self, path):
        """Compare policy_io.json (export_policy_io.py) with this file's constants, if it is for this policy."""
        if not os.path.exists(path):
            self._logger.info(f"{path} not found - skipping the I/O check")
            return
        with open(path) as f:
            pio = json.load(f)
        names = [n for n, _ in pio["policy_obs_terms"]]
        dim = sum(int(np.prod(d)) for _, d in pio["policy_obs_terms"])
        if dim != self._obs_dim:
            self._logger.warn(f"{path} describes a {dim}-input policy, this one takes {self._obs_dim} - skipping the check")
            return
        default = dict(zip(pio["joint_names"], pio["default_joint_pos"]))
        errors = []
        if names != OBS_TERMS + (["head_cmd"] if self._head_cmd_mode else []):
            errors.append(f"inputs {names}")
        if pio["joint_names"] != JOINT_NAMES or pio["action_joint_names"] != JOINT_NAMES:
            errors.append("joint order")
        errors += [f"default {j} {default[j]:+.3f} (here {DEFAULT_JOINT_POS[j]:+.3f})"
                   for j in JOINT_NAMES if abs(default.get(j, np.inf) - DEFAULT_JOINT_POS[j]) > 1e-4]
        if any(abs(a - ACTION_SCALE) > 1e-6 for a in pio["action_scale"]) or abs(pio["step_dt"] - POLICY_DT) > 1e-6:
            errors.append(f"action scale {set(pio['action_scale'])} / step_dt {pio['step_dt']}")
        if errors:
            raise RuntimeError(f"{path} does not match this controller: " + "; ".join(errors))
        self._logger.info(f"{path}: inputs, joint order, default pose and action scale match")

    def _get_stamp_prefix(self) -> str:
        import time
        now = time.time()
        now_ros = self.get_clock().now().nanoseconds / 1e9
        return f'[{now}][{now_ros}]'


def main(args=None):
    rclpy.init(args=args)
    node = H2FullbodyController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()


# ============================================================================
# SETUP NOTES
#
# 1. IMU sensor on the pelvis + ActionGraph "ROS_Imu" (On Physics Step ->
#    Isaac Read IMU (Read Gravity unchecked) -> ROS2 Publish IMU "imu",
#    with Isaac Read Simulation Time, Reset on Stop checked).
# 2. Existing /joint_states publisher and /joint_command -> Articulation
#    Controller graphs unchanged.
# 3. Start this node BEFORE pressing Play.
# 4. Head override: the camera TF (pelvis <- Camera) must come from a TF
#    tree that includes head_pitch_joint (Isaac TF publisher or
#    robot_state_publisher on /joint_states), NOT a static transform —
#    otherwise the navigator's box estimate will be wrong once the head tilts.
# ============================================================================