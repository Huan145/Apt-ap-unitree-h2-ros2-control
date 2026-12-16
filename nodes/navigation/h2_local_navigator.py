#!/usr/bin/env python3
"""
H2 Local Navigator — stop-and-look square approach to the KLT box.

The walking policy only moves at |vx|,|vy| >= 0.2 m/s and |wz| >= 0.7 rad/s,
and box poses lag and have gaps. Smooth proportional control is impossible,
so the robot moves in discrete PULSES:

  OBSERVE  stand still; wait for poses stamped >= settle_s after the last
           motion (stationary frames only: no image/TF time skew), restart the
           box filter on them, then plan ONE pulse
  MOVE     execute it, ended by measured progress: odometry (TF
           odom_frame<-pelvis; Isaac Sim: -p odom_frame:=world), else the IMU
           gyro for turns, else time (distance / speed); then OBSERVE
  With odometry the box (static) is also averaged over the last obs_avg
  observations in odom_frame, which cuts the per-frame axis noise, and the
  overrun after each stop is measured: the next pulse of that axis stops
  that much early (turn_lead / walk_lead are only the starting values).

Image time: FoundationPose (Isaac ROS 4.4) tracks every frame but stamps each
result with the image of the last full estimate, so a stamp repeats for a
whole reset_period. A repeated stamp is replaced by arrival - pose_latency_s
(the result is from the newest frame); a new stamp is kept (the estimate's own
image). TF lookups and the settle_s rule then use the real image time, and a
look does not wait for the next estimate. Confirming looks (a jump, the second
in-tolerance look) need poses of a NEWER estimate (up to confirm_wait_s): the
tracking after one wrong estimate stays wrong, so it cannot confirm itself.

Plan (pelvis frame, from the box estimate):
  n  box normal pointing at the robot (perpendicular to the grasp axis, i.e.
     along the box center line between the two grasp faces)
  T  goal       = box + standoff_x * n + lateral_offset * (robot's left)
  P  approach point = box + approach_dist * n + lateral_offset * (robot's left),
     in front of the box face, not at the box center
  APPROACH (further than approach_tol from P): aim at P (yaw, within aim_tol),
        walk straight at it (x)
  FINAL ALIGN (from then on; back to APPROACH if it ends up approach_tol + 0.4
        from P): back off if closer than the goal (x), else square up (yaw) /
        sidestep onto the line (y), whichever keeps the box in the image
        (fresh poses beat memory, square-up first if both or neither), and
        walk in (x) to the standoff only once square and on the line
  succeeded: within tolerance on done_obs consecutive observations AND the
  robot has stood still (odometry: within still_pos / still_yaw) for
  done_hold_s; every observation meanwhile must stay in tolerance (confirming
  observations allow tol * confirm_hyst: estimate noise). One [CHECK] line per
  final-alignment observation shows each condition against its tolerance.

Box not in view:
  - poses whose center is too close to the image edge (a partly visible box
    gives wrong poses) are ignored, counted as edge=; a side edge is
    remembered as the direction to turn to, a top/bottom edge makes the head
    re-aim
  - an observation that jumps from the remembered box (obs_jump, obs_jump_ang)
    is only acted on once the next observation confirms it
  - no stationary pose within look_s: if the box was seen before, plan from
    its remembered position (odometry, else dead reckoning of the pulses), so
    a turn or sidestep that takes it out of the image does not stop the run;
    if it should be in view: turn towards an edge pose if there was one;
    NaN poses (FoundationPose sees something it cannot fit): wait, fail after
    lost_grace_s; nothing at all for 2 * look_s: the memory is wrong, scan
  - never seen: SCAN, first tilting the head so the camera looks scan_look_down
    below horizontal, then in scan_step
    turns (towards an edge pose if there was one); fail after scan_max of
    turning without seeing it

Head (head_pitch_cmd, consumed by h2_fullbody_controller; NaN = release): the
box estimate (or the remembered box) is projected through the CURRENT TF into
the camera; the head turns by its vertical angle off the image center. The TF
holds the real head angle and the camera mount, so no image timing and no
mount calibration are involved. Re-aimed at every observation, and while
waiting whenever the box is more than head_reaim off center (the wait for a
stationary pose then restarts). Poses with the box outside box_z_min..max
(pelvis frame) are rejected: a box on a table is never on the floor.

  ros2 service call /h2_local_navigator/start  std_srvs/srv/Trigger
  ros2 service call /h2_local_navigator/cancel std_srvs/srv/Trigger
"""

import json
import math
from collections import deque
from enum import Enum

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data

import tf2_ros
from geometry_msgs.msg import Twist, PointStamped
from std_msgs.msg import String, Float64
from sensor_msgs.msg import Imu, JointState
from std_srvs.srv import Trigger
from vision_msgs.msg import Detection3DArray

TF_ERRORS = (tf2_ros.LookupException, tf2_ros.ConnectivityException,
             tf2_ros.ExtrapolationException)
DEG = math.pi / 180.0

PARAMS = dict(
    tracking_topic="/tracking/output", cmd_vel_topic="cmd_vel",
    imu_topic="imu", joint_states_topic="joint_states",
    head_pitch_topic="head_pitch_cmd",
    pelvis_frame="pelvis", camera_frame="Camera", control_rate_hz=20.0,
    odom_frame="odom",        # fixed frame for pulse progress ("" = off); sim: world
    # goal geometry
    standoff_x=0.38,          # goal: box center -> pelvis along the box normal, m
    lateral_offset=0.0,       # m, end this far to the robot's LEFT of the box center
                              # line (+ left, - right; the box then appears on the other side)
    approach_dist=0.40,       # m, the approach walks to this point in front of the box
                              # center (along the box normal), then the final alignment
    approach_tol=0.10,        # m, within this of the approach point: final alignment
    aim_tol=10.0 * DEG,       # approach: turn at the box first if it is further off
    # motion limits (policy only moves at or above the minimums)
    v_min=0.2, v_max=0.45,    # m/s; backward always uses v_min
    v_side_max=0.23,          # m/s, sidestep speed limit
    v_final_max=0.25,         # m/s, forward speed limit in the final alignment
    w_min=0.70, w_max=0.70,   # rad/s
    kp_lin=1.0, kp_ang=1.5,   # pulse speed = clamp(kp * error, min, max)
    walk_gain=1.0,            # actual / commanded walking speed (pulse timing)
    turn_gain=1.0,            # actual / commanded yaw rate (timed turns only)
    turn_lead=2.0 * DEG,      # measured turns: stop this early (policy stop lag)
    walk_lead=0.02,           # measured walks: stop this early, m
    lead_learn=0.5,           # odometry: weight of the newest measured overrun
    pulse_min_s=0.25,         # shortest walking / timed-turn pulse
    max_pulse_s=2.0,          # longest forward pulse before re-observing
    sidestep_max_s=2.0,       # longest sidestep pulse (policy trips on long ones)
    # observation / termination
    pos_tol=0.09, yaw_tol=10.0 * DEG,
    settle_s=0.4,             # after a pulse, only use frames stamped this much later
    pose_latency_s=0.05,      # s (sim), image -> tracking result: a repeated stamp
                              # becomes arrival - this (see "Image time" above)
    obs_min_msgs=1,           # stationary poses per observation
    obs_avg=3,                # with odometry: observations averaged in odom_frame
    obs_jump=0.10,            # a box estimate that moves more than this (m) or turns
    obs_jump_ang=20.0 * DEG,  # more than this is only believed when the next
                              # observation confirms it (the box does not move)
    done_obs=2,               # consecutive in-tolerance observations to succeed
    done_hold_s=2.0,          # s (sim) standing still and in tolerance before succeeding
    still_pos=0.02, still_yaw=2.0 * DEG,  # odometry: moving more than this from where
                              # the robot stopped restarts the done_hold_s clock
    confirm_hyst=1.4,         # tolerance factor on the confirming observations
    confirm_wait_s=2.5,       # s (sim): a confirming look waits this long for a newer
                              # FoundationPose estimate, then takes tracking poses
    nav_timeout_s=180.0,      # whole run, sim s
    look_s=3.0,               # no stationary pose this long -> box counts as unseen
    far_dist=3.0, far_wait_s=1.0,  # remembered box further than far_dist (m): no pose
                              # within far_wait_s (sim s) -> plan from memory at once
    lost_grace_s=8.0,         # box should be in view but no pose this long -> fail
    # view gate / search (camera: fx 412.31, 720 px -> 41 deg half FOV)
    fov_half=41.0 * DEG, view_margin=4.0 * DEG, view_min=10.0 * DEG,
    box_half=0.24,            # m, half the box width (0.48): it must fit in the image
    fov_half_v=37.0 * DEG,    # vertical half FOV = atan(height / 2 / fy): CHECK camera_info
    box_half_v=0.075,         # m, half the box height (0.15)
    plan_margin=8.0 * DEG,    # a planned move must keep the box this far inside the limit
    scan_dir=1.0,             # +1 scan to the left
    scan_step=35.0 * DEG, scan_max=400.0 * DEG,
    scan_look_down=20.0 * DEG,  # camera axis this far below horizontal while scanning
                              # (set through TF: any mount; sees ~0.5 m to far)
    pose_lpf_alpha=0.35, min_horizontal_y=0.20,
    box_z_min=-0.30, box_z_max=0.50,   # m, plausible box center height (pelvis frame)
    # head aiming
    head_enable=True, head_joint="head_pitch_joint",
    head_pitch_sign=1.0,      # +1: positive joint angle looks DOWN
    head_pitch_min=0.0,       # never look up: the box on a table is below the camera
    head_pitch_max=0.6,
    head_deadband=1.0 * DEG,  # at an observation: ignore smaller corrections
    head_reaim=8.0 * DEG,     # while waiting: re-aim if the box is this far off center
    head_hold_after_done=True,
    # debug
    log_period_s=0.5, log_poses=False,
)


def quat_to_rot(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def wrap_half(a):
    """Wrap to [-pi/2, pi/2] (an axis has no direction)."""
    a = math.atan2(math.sin(a), math.cos(a))
    return a - math.pi if a > math.pi / 2 else a + math.pi if a < -math.pi / 2 else a


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clamp(x, lo, hi):
    return min(max(x, lo), hi)


def secs(d):
    return d.nanoseconds * 1e-9


class Phase(Enum):
    IDLE = "idle"
    OBSERVE = "observe"
    MOVE = "move"
    DONE = "succeeded"
    FAILED = "failed"


class H2LocalNavigator(Node):

    def __init__(self):
        super().__init__("h2_local_navigator")
        self.set_parameters([rclpy.parameter.Parameter(
            "use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        for k, v in PARAMS.items():
            setattr(self, k, self.declare_parameter(k, v).value)

        self.phase = Phase.IDLE
        self.start_time = self.pulse = None
        self.obs_after = self.obs_since = None   # obs_after: sim ns
        self.obs_n = self.good = 0
        self.bx = self.by = self.bz = self.gy = None
        self.last_stamp = self.last_rx = self.gyro_z = None
        self.fp_stamp = self.confirm_fp = None   # ns: newest estimate / to confirm
        self.head_cmd = self.head_q = self.head_img_err = None
        self.obs_hist = deque(maxlen=max(1, self.obs_avg))
        self.lead = dict(yaw=self.turn_lead, x=self.walk_lead, y=self.walk_lead)
        self.last_pulse, self.final = None, False
        self.edge, self.scanned, self.dr = None, 0.0, [0.0, 0.0, 0.0]
        self.suspect = self.vedge = None
        self.still_ref = self.still_since = None   # odom pose / time the robot stood still
        self.nan_run, self.nan_since = 0, None
        self.scan_pitched = False
        self.last_cmd, self.last_hb = (0.0, 0.0, 0.0), None
        self.n = dict(rx=0, acc=0, tf_fail=0, rej=0, nan=0, edge=0, fb=0, restamp=0,
                      pulses=0, cmds=0)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.create_subscription(Detection3DArray, self.tracking_topic,
                                 self.on_tracking, 10)
        self.create_subscription(Imu, self.imu_topic, self.on_imu,
                                 qos_profile_sensor_data)
        self.create_subscription(JointState, self.joint_states_topic,
                                 self.on_joint_states, 50)
        self.pub_cmd = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.pub_head = self.create_publisher(Float64, self.head_pitch_topic, 10)
        self.pub_point = self.create_publisher(PointStamped, "~/target_point", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_status = self.create_publisher(String, "~/status", latched)
        self.pub_result = self.create_publisher(String, "~/result", latched)
        self.create_service(Trigger, "~/start", self.on_start)
        self.create_service(Trigger, "~/cancel", self.on_cancel)
        self.dt = 1.0 / self.control_rate_hz
        self.create_timer(self.dt, self.control_step)

        self.publish_status()
        self.get_logger().info(
            f"H2 local navigator (stop-and-look) | standoff {self.standoff_x:.2f} m, "
            f"lateral offset {self.lateral_offset:+.2f} m (+ = robot's left), "
            f"approach point {self.approach_dist:.2f} m in front | v [{self.v_min},{self.v_max}] m/s, "
            f"w [{self.w_min},{self.w_max}] rad/s | tol {self.pos_tol} m / "
            f"{self.yaw_tol / DEG:.1f} deg | settle {self.settle_s}s, "
            f"{self.obs_min_msgs} msgs/obs, done after {self.done_obs} obs and "
            f"{self.done_hold_s:.1f}s still | side <= {self.v_side_max}, final fwd <= "
            f"{self.v_final_max} m/s | "
            f"head {'ON' if self.head_enable else 'off'}")

    # ---------------- inputs ----------------

    def on_tracking(self, msg):
        self.n["rx"] += 1
        if not msg.detections:
            return
        pose = msg.detections[0].results[0].pose.pose
        p, o = pose.position, pose.orientation
        if not all(map(math.isfinite, (p.x, p.y, p.z, o.x, o.y, o.z, o.w))):
            self.n["nan"] += 1             # FoundationPose has no pose (estimating/lost)
            if self.nan_run == 0:
                self.nan_since = self.get_clock().now()
            self.nan_run += 1
            if self.nan_run == 30:
                self.get_logger().warn("[POSE] FoundationPose is sending NaN poses "
                                       "(no pose for the box)")
            return
        if self.nan_run:
            if self.nan_run >= 30:
                self.get_logger().info(
                    f"[POSE] valid poses again after {self.nan_run} NaN messages "
                    f"({secs(self.get_clock().now() - self.nan_since):.1f}s)")
            self.nan_run = 0
        self.image_time(msg)
        T = self.lookup_pelvis_cam(msg.header.stamp)
        if T is None:
            self.n["tf_fail"] += 1
            return
        raw = T[:3, :3] @ np.array([p.x, p.y, p.z]) + T[:3, 3]
        if not self.view_ok(p.x, p.z):
            # partly visible box: wrong pose, but it says which way to turn
            self.n["edge"] += 1
            st = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds
            if self.obs_after is not None and st >= self.obs_after:
                self.edge = math.atan2(raw[1], raw[0])
            self.get_logger().warn(f"[VIEW] pose ignored: box center "
                                   f"{math.degrees(math.atan2(p.x, p.z)):+.0f} deg off "
                                   f"the camera axis", throttle_duration_sec=2.0)
            return
        if not self.view_ok(p.y, p.z, vertical=True):
            # box at the top/bottom edge: wrong pose, but it says where to look
            self.n["edge"] += 1
            st = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds
            if self.obs_after is not None and st >= self.obs_after:
                self.vedge = math.atan2(p.y, p.z)
            self.get_logger().warn(f"[VIEW] pose ignored: box center "
                                   f"{math.degrees(math.atan2(p.y, p.z)):+.0f} deg "
                                   f"below the image center", throttle_duration_sec=2.0)
            return
        y_h = (T[:3, :3] @ quat_to_rot(o)[:, 1])[:2]
        norm = float(np.linalg.norm(y_h))
        if norm < self.min_horizontal_y:
            self.n["rej"] += 1
            self.get_logger().warn(f"[POSE] rejected: box Y near-vertical "
                                   f"(|y_h|={norm:.2f})", throttle_duration_sec=2.0)
            return
        y_h = y_h / norm
        if not self.box_z_min <= raw[2] <= self.box_z_max:
            self.n["rej"] += 1
            self.get_logger().warn(f"[POSE] rejected: box {raw[2]:+.2f} m above the "
                                   f"pelvis (not on a table)", throttle_duration_sec=2.0)
            return
        if self.gy is not None and np.dot(y_h, self.gy) < 0:
            y_h = -y_h                               # keep the axis sign stable

        now, stamp = self.get_clock().now(), rclpy.time.Time.from_msg(msg.header.stamp)
        self.last_rx, self.last_stamp = now, stamp   # last ACCEPTED pose

        obs = (self.obs_after is not None and stamp.nanoseconds >= self.obs_after
               and (self.confirm_fp is None or self.fp_stamp != self.confirm_fp))
        if self.bx is None or (obs and self.obs_n == 0):
            # first frame of a stationary observation: restart the filter
            self.bx, self.by, self.bz = map(float, raw)
            self.gy = y_h
        else:
            a = self.pose_lpf_alpha
            self.bx += a * (raw[0] - self.bx)
            self.by += a * (raw[1] - self.by)
            self.bz += a * (raw[2] - self.bz)
            v = (1 - a) * self.gy + a * y_h
            self.gy = v / np.linalg.norm(v)
        self.obs_n += obs
        self.n["acc"] += 1
        if self.log_poses:
            self.get_logger().info(
                f"[POSE] raw=({raw[0]:.3f},{raw[1]:.3f},{raw[2]:.3f}) "
                f"filt=({self.bx:.3f},{self.by:.3f},{self.bz:.3f}) "
                f"axis=({self.gy[0]:.2f},{self.gy[1]:.2f}){' [obs]' if obs else ''}")

    def image_time(self, msg):
        """Set msg.header.stamp to the image time (see "Image time" above): a new
        stamp is kept, a repeated one (or none) becomes arrival - pose_latency_s.
        fp_stamp (the newest estimate) also tells which estimate a pose follows."""
        st = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds
        now = self.get_clock().now().nanoseconds
        if st > 0 and (self.fp_stamp is None or st > self.fp_stamp
                       or now < self.fp_stamp):   # (or sim time went back)
            self.fp_stamp = st                    # ns of the newest full estimate
            return
        self.n["restamp"] += 1
        t = now - int(self.pose_latency_s * 1e9)
        msg.header.stamp = rclpy.time.Time(nanoseconds=max(t, 0)).to_msg()

    def lookup_pelvis_cam(self, stamp=None):
        t = rclpy.time.Time() if stamp is None else rclpy.time.Time.from_msg(stamp)
        for when, fallback in ((t, False), (rclpy.time.Time(), True)):
            if not fallback and t.nanoseconds <= 0:
                continue
            try:
                ts = self.tf_buffer.lookup_transform(
                    self.pelvis_frame, self.camera_frame, when,
                    timeout=Duration(seconds=0.05))
            except TF_ERRORS as e:
                if fallback:
                    self.get_logger().warn(f"[TF] {self.pelvis_frame}<-"
                                           f"{self.camera_frame} failed: {e}",
                                           throttle_duration_sec=2.0)
                continue
            if fallback and stamp is not None:
                self.n["fb"] += 1
            tr, ro = ts.transform.translation, ts.transform.rotation
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = quat_to_rot(ro), (tr.x, tr.y, tr.z)
            return M
        return None

    def view_ok(self, a, z, margin=0.0, vertical=False):
        """Box center far enough inside the image for the whole box to be in it
        (and margin more). a = camera optical x (right), or y (down) if vertical."""
        if z <= 0.05:
            return False
        fov, half = ((self.fov_half_v, self.box_half_v) if vertical
                     else (self.fov_half, self.box_half))
        lim = max(fov - self.view_margin - math.atan2(half, math.hypot(a, z)),
                  self.view_min)
        return abs(math.atan2(a, z)) <= lim - margin

    def in_view(self, b, yaw=0.0, dx=0.0, dy=0.0, margin=0.0):
        """Would a box at pelvis-frame b be in view after turning by yaw or
        walking by (dx, dy)?"""
        T = self.lookup_pelvis_cam()
        if T is None:
            return True
        c, s = math.cos(yaw), math.sin(yaw)
        x, y = b[0] - dx, b[1] - dy
        q = np.array([c * x + s * y, -s * x + c * y, b[2]])
        x, _, z = T[:3, :3].T @ (q - T[:3, 3])
        return self.view_ok(x, z, margin)

    def on_imu(self, msg):
        wz = msg.angular_velocity.z
        if math.isfinite(wz):
            if self.gyro_z is None:
                self.get_logger().info("[IMU] gyro received: turns are closed-loop")
            self.gyro_z = wz

    def odom_pose(self):
        """(x, y, yaw) of the pelvis in odom_frame, or None."""
        if not self.odom_frame:
            return None
        try:
            ts = self.tf_buffer.lookup_transform(self.odom_frame, self.pelvis_frame,
                                                 rclpy.time.Time())
        except TF_ERRORS:
            return None
        t, q = ts.transform.translation, ts.transform.rotation
        return (t.x, t.y, math.atan2(2 * (q.w * q.z + q.x * q.y),
                                     1 - 2 * (q.y * q.y + q.z * q.z)))

    def pose_age(self):
        return (float("inf") if self.last_stamp is None
                else secs(self.get_clock().now() - self.last_stamp))

    def rx_age(self):
        return (float("inf") if self.last_rx is None
                else secs(self.get_clock().now() - self.last_rx))

    # ---------------- planning ----------------

    def goal(self, standoff=None):
        """Pelvis frame: goal T (standoff_x, or `standoff`, in front of the box,
        lateral_offset to the robot's left of its center line), the robot's
        distance to the left of that offset line (lateral error), yaw error to be
        square to the box."""
        g, b = self.gy, np.array([self.bx, self.by])
        n = np.array([g[1], -g[0]])
        if np.dot(n, b) > 0:
            n = -n                                   # normal points box -> robot
        left = np.array([n[1], -n[0]])               # robot's left when it faces the box
        eyaw = wrap(math.atan2(-n[1], -n[0]))   # turn to FACE the box (not just parallel
                                                 # to it: it can arrive from the side)
        s = self.standoff_x if standoff is None else standoff
        return (b + s * n + self.lateral_offset * left,
                float(np.dot(-b, left)) - self.lateral_offset, eyaw)

    def plan(self):
        """Next pulse (axis, signed amount, why); axis None = in tolerance."""
        T, lat, eyaw = self.goal()
        P = self.goal(self.approach_dist)[0]       # approach point in front of the box
        d, bearing = math.hypot(*P), math.atan2(P[1], P[0])
        if self.final and d > self.approach_tol + 0.4:
            self.final = False                     # ended up far away: approach again
        if (not self.final and d > self.approach_tol
                and not (d < 0.4 and abs(bearing) > math.pi / 2)):   # (overshot: align)
            if abs(bearing) > self.aim_tol:
                return "yaw", bearing, f"aim at the point in front of the box ({d:.2f} m)"
            return "x", d, f"walk to the point in front of the box ({d:.2f} m)"
        self.final = True
        k = self.confirm_hyst if self.good else 1.0
        tol, ytol = self.pos_tol * k, self.yaw_tol * k
        if T[0] < -tol:                # too close to the box: back off before anything
            return "x", float(T[0]), "back off (closer than goal)"
        moves = [m for ok, m in (
            (abs(eyaw) > ytol, ("yaw", eyaw, "square up")),
            (abs(T[1]) > tol, ("y", float(T[1]), "sidestep onto center line"))) if ok]
        if not moves:                  # walking in comes last: never beside the box
            return ("x", float(T[0]), "walk in") if T[0] > tol else (None, 0.0, "in tolerance")
        b = (self.bx, self.by, self.bz)
        for ax, a, why in moves:                  # first move keeping the box in view
            if self.in_view(b, *{"yaw": (a, 0, 0), "x": (0, a, 0), "y": (0, 0, a)}[ax],
                            margin=self.plan_margin):
                return ax, a, why
        return moves[0]

    # ---------------- control ----------------

    def control_step(self):
        if self.phase == Phase.DONE and self.head_hold_after_done:
            self.publish_head()        # keep holding: no controller timeout
            return
        if self.phase not in (Phase.OBSERVE, Phase.MOVE):
            return
        now = self.get_clock().now()
        elapsed = secs(now - self.start_time)
        if elapsed > self.nav_timeout_s:
            self.fail(f"timeout {elapsed:.0f}s > {self.nav_timeout_s:.0f}s")
            return
        self.publish_head()
        if self.phase == Phase.MOVE:
            self.step_move(now)
        else:
            self.track_still(now)
            self.step_observe(now)
        self.heartbeat(now)

    def observe(self, now, settle=None, confirm=False):
        """confirm: only poses that follow a newer FoundationPose estimate count."""
        self.pulse = self.edge = self.vedge = None
        self.confirm_fp = self.fp_stamp if confirm else None
        self.obs_after = (now + Duration(seconds=self.settle_s if settle is None
                                         else settle)).nanoseconds
        self.obs_n, self.obs_since, self.nan0 = 0, now, self.n["nan"]
        self.set_phase(Phase.OBSERVE)

    def step_observe(self, now):
        self.publish_cmd(Twist(), "observe: standing still")
        if (self.confirm_fp is not None
                and secs(now - self.obs_since) > self.confirm_wait_s):
            self.confirm_fp = None              # no newer estimate: confirm on tracking
        if self.obs_n < self.obs_min_msgs:
            if self.vedge is not None and self.head_enable:   # box at top/bottom edge
                q = self.head_q if self.head_q is not None else (self.head_cmd or 0.0)
                t = clamp(q + self.head_pitch_sign * self.vedge,
                          self.head_pitch_min, self.head_pitch_max)
                self.vedge = None
                if self.head_cmd is None or abs(t - self.head_cmd) >= self.head_deadband:
                    self.get_logger().info(f"[HEAD] box at the image edge: "
                                           f"{t / DEG:+.1f} deg")
                    self.head_cmd = t
                    self.publish_head()
                    self.obs_after = (now + Duration(seconds=self.settle_s)).nanoseconds
                    self.obs_n = 0
                    return
            mem = self.memory()
            b = (mem[0], mem[1], self.bz) if mem else None
            if (mem or self.rx_age() < self.look_s) and self.publish_head(
                    update=True, b=b, off_center=self.head_reaim):  # not on a stale estimate
                self.obs_after = (now + Duration(seconds=self.settle_s)).nanoseconds
                self.obs_n = 0                      # frames must show the new view
                return
            waited = secs(now - self.obs_since)
            if (mem and math.hypot(mem[0], mem[1]) > self.far_dist
                    and waited >= self.far_wait_s):    # far: no pose is normal, walk on
                self.learn_lead()
                self.bx, self.by, self.gy = mem
                self.act(now, f" (from memory: {math.hypot(mem[0], mem[1]):.1f} m away, "
                              f"no pose for {waited:.1f}s)", fresh=False)
                return
            if waited >= self.look_s:
                self.box_unseen(now, waited)
            return
        self.scanned, self.scan_pitched = 0.0, False
        self.learn_lead()
        fused = self.fuse_obs()
        if not fused:                               # unconfirmed jump: look again
            self.observe(now, settle=0.0, confirm=True)
            return
        self.act(now, f" (avg of {fused})" if fused > 1 else "")

    def track_still(self, now):
        """Restart the stand-still clock whenever odometry shows the pelvis more
        than still_pos / still_yaw away from where it settled (run-on, drift).
        Without odometry the clock runs from the end of the last pulse."""
        o, r = self.odom_pose(), self.still_ref
        if o is not None and (r is None or math.hypot(o[0] - r[0], o[1] - r[1])
                              > self.still_pos or abs(wrap(o[2] - r[2])) > self.still_yaw):
            self.still_ref, self.still_since = o, now

    def held(self, now):
        return 0.0 if self.still_since is None else secs(now - self.still_since)

    def box_unseen(self, now, waited):
        """No stationary pose for look_s: plan from memory, or scan."""
        mem = self.memory()
        if mem is not None:
            if self.in_view((mem[0], mem[1], self.bz)):
                if self.edge is not None and self.scanned < self.scan_max:
                    turn = clamp(self.edge, -self.scan_step, self.scan_step)
                    self.scanned += abs(turn)
                    self.learn_lead()
                    self.start_pulse(now, "yaw", turn, "re-center: box at the image edge")
                    self.step_move(now)
                elif self.n["nan"] == self.nan0 and waited > 2 * self.look_s:
                    # nothing at all (no NaN, no edge pose): the memory is wrong
                    self.get_logger().warn("[OBS] box not where it was remembered: "
                                           "dropping the memory, scanning")
                    self.obs_hist.clear()
                    self.scan_pitched = False
                    self.observe(now)
                elif waited > self.lost_grace_s:
                    nan = self.n["nan"] - self.nan0
                    self.fail(f"box should be in view but no pose for {waited:.1f}s ("
                              + (f"{nan} NaN poses meanwhile: FoundationPose lost it "
                                 f"and its re-estimation fails" if nan else
                                 f"edge={self.n['edge']}, last accepted "
                                 f"{self.rx_age():.2f}s ago") + ")")
                return                                  # keep waiting
            self.learn_lead()
            self.bx, self.by, self.gy = mem
            self.act(now, " (from memory: out of view)", fresh=False)
            return
        if self.scanned >= self.scan_max:
            self.fail(f"box not found after turning {self.scanned / DEG:.0f} deg")
            return
        T = self.lookup_pelvis_cam() if self.head_enable and not self.scan_pitched else None
        if T is not None:                           # look from the search pitch first
            self.scan_pitched = True
            ax = T[:3, 2]                           # camera optical axis in the pelvis frame
            down = math.atan2(-ax[2], math.hypot(ax[0], ax[1]))
            q = self.head_q if self.head_q is not None else (self.head_cmd or 0.0)
            self.head_cmd = clamp(q + self.head_pitch_sign * (self.scan_look_down - down),
                                  self.head_pitch_min, self.head_pitch_max)
            self.get_logger().info(f"[HEAD] scan pitch {self.head_cmd / DEG:+.1f} deg "
                                   f"(camera {self.scan_look_down / DEG:.0f} deg down)")
            self.publish_head()
            self.observe(now)
            return
        if self.edge is not None:
            turn = clamp(self.edge, -self.scan_step, self.scan_step)
            why = "scan: turn to the box at the image edge"
        else:
            turn, why = self.scan_dir * self.scan_step, "scan for the box"
        self.scanned += abs(turn)
        self.learn_lead()
        self.start_pulse(now, "yaw", turn, why)
        self.step_move(now)

    def act(self, now, note, fresh=True):
        axis, amount, why = self.plan()
        T, lat, eyaw = self.goal()
        if axis is None and not fresh:                  # at the goal by memory only
            axis, amount, why = "yaw", math.atan2(self.by, self.bx), "turn to the box"
        self.publish_point(T)
        self.get_logger().info(
            f"[OBS] box=({self.bx:+.3f},{self.by:+.3f},{self.bz:+.3f}) "
            f"goal=({T[0]:+.3f},{T[1]:+.3f}) lat={lat:+.3f} "
            f"yaw={eyaw / DEG:+.1f}deg{note} -> {why}")
        if self.final and fresh:
            self.log_check(T, eyaw, now, axis is None)
        if axis is None:
            self.good += 1
            if self.good >= self.done_obs and self.held(now) >= self.done_hold_s:
                self.succeed(T, eyaw, self.held(now))
            else:
                self.observe(now, settle=0.0,       # keep checking; the confirming
                             confirm=self.good < self.done_obs)   # look: newer estimate
            return
        self.good = 0
        self.publish_head(update=True)              # re-aim once per observation
        self.start_pulse(now, axis, amount, why)
        self.step_move(now)

    def log_check(self, T, eyaw, now, ok_all):
        """The final position check, one line: each condition, value, tolerance."""
        k = self.confirm_hyst if self.good else 1.0
        tol, ytol = self.pos_tol * k, self.yaw_tol * k
        ok = lambda c: "ok" if c else "NO"
        o, r = self.odom_pose(), self.still_ref
        moved = (f", {100 * math.hypot(o[0] - r[0], o[1] - r[1]):.1f} cm / "
                 f"{abs(wrap(o[2] - r[2])) / DEG:.1f} deg from where it stopped"
                 if o is not None and r is not None else " (no odometry: since the last pulse)")
        good = self.good + 1 if ok_all else 0
        self.get_logger().info(
            f"[CHECK] forward {100 * T[0]:+.1f} cm ({ok(abs(T[0]) <= tol)}, tol "
            f"{100 * tol:.1f}) | sideways {100 * T[1]:+.1f} cm ({ok(abs(T[1]) <= tol)}, "
            f"tol {100 * tol:.1f}; + = goal to the left) | yaw {eyaw / DEG:+.1f} deg "
            f"({ok(abs(eyaw) <= ytol)}, tol {ytol / DEG:.1f}; + = turn left) | box "
            f"{100 * self.by:+.1f} cm left of straight ahead, {math.hypot(self.bx, self.by):.3f}"
            f" m away | in tolerance {good}/{self.done_obs} obs, still "
            f"{self.held(now):.1f}/{self.done_hold_s:.1f} s{moved}")

    def progress(self, p, o):
        """Signed progress of pulse p along its axis, in its start frame."""
        x0, y0, th0 = p["o0"]
        dx, dy = o[0] - x0, o[1] - y0
        if p["axis"] == "yaw":
            d = wrap(o[2] - th0)
        elif p["axis"] == "x":
            d = math.cos(th0) * dx + math.sin(th0) * dy
        else:
            d = -math.sin(th0) * dx + math.cos(th0) * dy
        return p["sign"] * d

    def learn_lead(self):
        """Odometry: how far the last pulse ran on after its stop -> new lead."""
        p, self.last_pulse = self.last_pulse, None
        o = self.odom_pose() if p and p["o0"] else None
        if o is None or "stop" not in p:
            return
        over = self.progress(p, o) - p["stop"]
        ax, k = p["axis"], self.lead_learn
        self.lead[ax] = max(0.0, (1 - k) * self.lead[ax] + k * over)
        u = 1 / DEG if ax == "yaw" else 1.0
        self.get_logger().info(f"[LEAD] {ax}: ran on {over * u:+.3g} after the stop "
                               f"-> lead {self.lead[ax] * u:.3g}")

    def frame(self):
        """(R, t) of the pelvis in a fixed frame: odometry if there is one, else
        dead reckoning of the pulses (self.dr)."""
        o = self.odom_pose() or self.dr
        c, s = math.cos(o[2]), math.sin(o[2])
        return np.array([[c, -s], [s, c]]), np.array(o[:2])

    def memory(self):
        """Remembered box (x, y, axis) in the current pelvis frame, or None."""
        if not self.obs_hist:
            return None
        R, t = self.frame()
        h = self.obs_hist
        G = np.sum([g for _, g in h], axis=0)
        b = R.T @ (np.mean([b for b, _ in h], axis=0) - t)
        return float(b[0]), float(b[1]), R.T @ (G / np.linalg.norm(G))

    def fuse_obs(self):
        """Store the observation in the fixed frame; with odometry average the
        (static) box over the last obs_avg. A jump from the memory is only
        believed when the next observation confirms it. Returns how many
        observations were averaged, 0 if this one waits for confirmation."""
        R, t = self.frame()
        B, G, h = t + R @ (self.bx, self.by), R @ self.gy, self.obs_hist
        if h:
            Bm = np.mean([b for b, _ in h], axis=0)
            Gm = np.sum([g for _, g in h], axis=0)
            d = float(np.linalg.norm(B - Bm))
            ang = math.acos(min(1.0, abs(float(np.dot(G, Gm))) / np.linalg.norm(Gm)))
            if d > self.obs_jump or ang > self.obs_jump_ang:
                s = self.suspect
                if s is None or (np.linalg.norm(B - s[0]) > self.obs_jump or
                                 abs(float(np.dot(G, s[1]))) < math.cos(self.obs_jump_ang)):
                    self.suspect = (B, G)
                    self.get_logger().warn(
                        f"[OBS] box jumped {d:.2f} m / {ang / DEG:.0f} deg from memory: "
                        f"not moving until the next observation confirms it")
                    self.bx, self.by, self.gy = self.memory()
                    return 0
                self.get_logger().info("[OBS] jump confirmed: restarting the memory")
                h.clear()
        self.suspect = None
        if self.odom_pose() is None:
            h.clear()                       # dead reckoning drifts: no averaging
        if h and np.dot(G, h[-1][1]) < 0:
            G = -G
        h.append((B, G))
        self.bx, self.by, self.gy = self.memory()
        return len(h)

    def start_pulse(self, now, axis, amount, why):
        a, sign = abs(amount), math.copysign(1.0, amount)
        if axis == "yaw":
            speed = clamp(self.kp_ang * a, self.w_min, self.w_max)
            dur = a / (speed * self.turn_gain)
            if self.gyro_z is None:
                dur = max(dur, self.pulse_min_s)
        else:
            vmax = (self.v_side_max if axis == "y" else self.v_min if sign < 0
                    else self.v_final_max if self.final else self.v_max)
            speed = clamp(self.kp_lin * a, self.v_min, vmax)
            cap = self.max_pulse_s if axis == "x" else self.sidestep_max_s
            dur = clamp(a / (speed * self.walk_gain), self.pulse_min_s, cap)
        if axis != "yaw":
            a = min(a, speed * self.walk_gain * dur)   # what one pulse may cover
        o0 = self.odom_pose()
        self.still_ref = self.still_since = None
        self.pulse = dict(axis=axis, sign=sign, speed=speed, amount=a, prog=0.0,
                          o0=o0, t0=now, t_end=now + Duration(seconds=dur),
                          t_max=now + Duration(seconds=2 * dur + 0.5), why=why)
        self.obs_after = None
        self.n["pulses"] += 1
        unit = (f"{sign * a / DEG:+.1f} deg" if axis == "yaw"
                else f"{sign * a:+.3f} m")
        src = ("odom" if o0 else "gyro" if axis == "yaw" and self.gyro_z is not None
               else "timed")
        self.get_logger().info(f"[PULSE] {axis} {unit} at {speed:.2f} for ~{dur:.2f}s "
                               f"({src}) | {why}")
        self.set_phase(Phase.MOVE)

    def step_move(self, now):
        p, yaw = self.pulse, self.pulse["axis"] == "yaw"
        o = self.odom_pose() if p["o0"] else None
        if o is not None:
            p["prog"] = self.progress(p, o)
        elif yaw and self.gyro_z is not None:
            p["prog"] += p["sign"] * self.gyro_z * self.dt
        measured = o is not None or (yaw and self.gyro_z is not None)
        if measured:
            lead = min(self.lead[p["axis"]] if o is not None else
                       self.turn_lead if yaw else self.walk_lead, 0.8 * p["amount"])
            done = p["prog"] >= p["amount"] - lead or now >= p["t_max"]
        else:
            done = now >= p["t_end"]
        if not done:
            cmd, v = Twist(), p["sign"] * p["speed"]
            if p["axis"] == "yaw":
                cmd.angular.z = v
            elif p["axis"] == "x":
                cmd.linear.x = v
            else:
                cmd.linear.y = v
            self.publish_cmd(cmd, p["why"])
            return
        self.publish_cmd(Twist(), "pulse done")
        p["stop"], self.last_pulse = p["prog"], p
        self.still_since = now                       # (odometry restarts it while it runs on)
        d = p["sign"] * (p["prog"] if measured else p["amount"])  # dead reckoning
        c, s = math.cos(self.dr[2]), math.sin(self.dr[2])
        if yaw:
            self.dr[2] += d
        else:
            ex, ey = (c, s) if p["axis"] == "x" else (-s, c)
            self.dr[0] += ex * d
            self.dr[1] += ey * d
        k, u = (1 / DEG, "deg") if yaw else (1.0, "m")
        self.get_logger().info(
            f"[PULSE] done after {secs(now - p['t0']):.2f}s"
            + (f", measured {p['prog'] * k:+.3g} of {p['amount'] * k:.3g} {u}"
               + (" (timeout)" if now >= p["t_max"] else "") if measured else ""))
        self.observe(now)

    # ---------------- head ----------------

    def on_joint_states(self, msg):
        if self.head_joint in msg.name:
            q = msg.position[msg.name.index(self.head_joint)]
            if math.isfinite(q):
                self.head_q = q

    def head_target(self, b=None):
        """Head angle that puts box b (pelvis frame; default: the estimate) in
        the vertical middle of the image, through the current TF."""
        if b is None:
            if self.bx is None:
                return None
            b = (self.bx, self.by, self.bz)
        T = self.lookup_pelvis_cam()
        if T is None:
            return None
        _, y, z = T[:3, :3].T @ (np.asarray(b, float) - T[:3, 3])
        if z < 0.05:
            return None
        self.head_img_err = math.atan2(y, z)          # + = box below the center
        q = self.head_q if self.head_q is not None else (self.head_cmd or 0.0)
        return clamp(q + self.head_pitch_sign * self.head_img_err,
                     self.head_pitch_min, self.head_pitch_max)

    def publish_head(self, update=False, b=None, off_center=0.0):
        """Publish the held head angle; with update, re-aim first if the box is
        at least off_center off the image center and the head can still move
        (>= head_deadband) towards it. True if it moved."""
        if not self.head_enable:
            return False
        moved = False
        if update:
            t = self.head_target(b)
            if t is not None and (self.head_cmd is None or (
                    abs(t - self.head_cmd) >= self.head_deadband
                    and abs(self.head_img_err) >= off_center)):
                self.get_logger().info(
                    f"[HEAD] {'aiming' if self.head_cmd is None else 're-aim'} at the "
                    f"box: {t / DEG:+.1f} deg (box {self.head_img_err / DEG:+.1f} deg "
                    f"off center)")
                self.head_cmd, moved = t, True
        if self.head_cmd is not None:
            self.pub_head.publish(Float64(data=float(self.head_cmd)))
        return moved

    def release_head(self, why):
        if not self.head_enable:
            return
        self.pub_head.publish(Float64(data=float("nan")))
        if self.head_cmd is not None:
            self.get_logger().info(f"[HEAD] released ({why})")
        self.head_cmd = None

    # ---------------- services / terminal ----------------

    def on_start(self, req, resp):
        self.start_time, self.good = self.get_clock().now(), 0
        self.obs_hist.clear()
        self.last_pulse, self.final = None, False
        self.scanned, self.dr, self.suspect = 0.0, [0.0, 0.0, 0.0], None
        self.scan_pitched = False
        self.still_ref, self.still_since = None, self.start_time
        seen = self.bx is not None and self.rx_age() < 1.0
        if seen:
            self.publish_head(update=True)
        self.observe(self.start_time)
        resp.success = True
        if seen:
            T, lat, eyaw = self.goal()
            resp.message = (f"Started: goal ({T[0]:.2f},{T[1]:.2f}) m, lateral "
                            f"{lat:+.2f} m, yaw error {eyaw / DEG:+.1f} deg")
        else:
            self.bx = self.by = self.bz = self.gy = None
            resp.message = "Started: box not in view, will scan for it"
        if self.odom_pose() is None:
            self.get_logger().warn(
                f"[ODOM] no TF '{self.odom_frame}'<-'{self.pelvis_frame}': pulses end "
                f"on {'the gyro (turns) / ' if self.gyro_z is not None else ''}time "
                f"(Isaac Sim: -p odom_frame:=world)")
        self.get_logger().info(f"[SRV] {resp.message}")
        return resp

    def on_cancel(self, req, resp):
        self.get_logger().info(f"[SRV] cancel | phase={self.phase.value}")
        self.publish_cmd(Twist(), "cancel")
        self.release_head("cancel")
        self.pulse = None
        self.set_phase(Phase.IDLE)
        resp.success, resp.message = True, "Cancelled."
        return resp

    def succeed(self, T, eyaw, held):
        self.publish_cmd(Twist(), "succeeded")
        self.set_phase(Phase.DONE)
        self.get_logger().info(
            f"[DONE] in tolerance and still for {held:.1f} s: goal {100 * T[0]:+.1f} cm "
            f"ahead, {100 * T[1]:+.1f} cm left, yaw {eyaw / DEG:+.1f} deg, box "
            f"{100 * self.by:+.1f} cm left of straight ahead (lateral_offset "
            f"{self.lateral_offset:+.2f} m)")
        result = dict(outcome="succeeded", held_s=round(held, 1),
                      lateral_offset_m=self.lateral_offset, dx_m=round(float(T[0]), 4),
                      dy_m=round(float(T[1]), 4), dyaw_deg=round(eyaw / DEG, 2),
                      box_x_m=round(self.bx, 4), box_y_m=round(self.by, 4),
                      box_z_m=round(self.bz, 4), pulses=self.n["pulses"],
                      lead_yaw_deg=round(self.lead["yaw"] / DEG, 2),
                      lead_x_m=round(self.lead["x"], 3),
                      head_pitch_deg=(None if self.head_cmd is None
                                      else round(self.head_cmd / DEG, 2)))
        self.publish_result(result)
        if not self.head_hold_after_done:
            self.release_head("succeeded")
        self.get_logger().info(f"[RESULT] {result}")
        self.log_counters()

    def fail(self, reason):
        self.publish_cmd(Twist(), f"failed: {reason}")
        self.release_head("failed")
        self.pulse = None
        self.set_phase(Phase.FAILED)
        self.publish_result(dict(outcome="failed", reason=reason))
        self.get_logger().error(f"[FAIL] {reason}")
        self.log_counters()

    # ---------------- output / debug ----------------

    def publish_cmd(self, cmd, why):
        """Single funnel for cmd_vel: blocks non-finite, logs every change."""
        v = (cmd.linear.x, cmd.linear.y, cmd.angular.z)
        if not all(map(math.isfinite, v)):
            self.get_logger().error(f"[CMD] BLOCKED non-finite {v} | {why}")
            cmd, v = Twist(), (0.0, 0.0, 0.0)
        new = tuple(round(x, 3) for x in v)
        if new != self.last_cmd:
            self.get_logger().info(f"[CMD] vx={v[0]:+.3f} vy={v[1]:+.3f} "
                                   f"wz={v[2]:+.3f} | {self.phase.value} | {why}")
            self.last_cmd = new
        self.n["cmds"] += 1
        self.pub_cmd.publish(cmd)

    def heartbeat(self, now):
        if self.last_hb is not None and secs(now - self.last_hb) < self.log_period_s:
            return
        self.last_hb = now
        if self.bx is None:
            geo = "box=none"
        else:
            T, lat, eyaw = self.goal()
            geo = (f"box=({self.bx:+.3f},{self.by:+.3f},{self.bz:+.3f}) "
                   f"goal=({T[0]:+.3f},{T[1]:+.3f}) lat={lat:+.3f} "
                   f"yaw={eyaw / DEG:+.1f}deg")
        step = (f"pulse {self.pulse['axis']}: {self.pulse['why']}" if self.pulse
                else f"obs {self.obs_n}/{self.obs_min_msgs}")
        head = ("head=policy" if self.head_cmd is None
                else f"head={self.head_cmd / DEG:+.1f}deg")
        if self.head_img_err is not None:
            head += f" img_err={self.head_img_err / DEG:+.1f}deg"
        c, n = self.last_cmd, self.n
        self.get_logger().info(
            f"[HB] {self.phase.value} | {step} | {geo} | {head} | "
            f"age={self.pose_age():.2f}s rx_age={self.rx_age():.2f}s | "
            f"cmd=({c[0]:+.3f},{c[1]:+.3f},{c[2]:+.3f}) | "
            + " ".join(f"{k}={v}" for k, v in n.items() if k != "cmds"))

    def log_counters(self):
        self.get_logger().info("[STATS] " + " ".join(f"{k}={v}" for k, v in self.n.items()))

    def set_phase(self, phase):
        if phase != self.phase:
            self.get_logger().info(f"Phase -> {phase.value}")
            self.phase = phase
            self.publish_status()

    def publish_status(self):
        running = self.phase in (Phase.OBSERVE, Phase.MOVE)
        self.pub_status.publish(String(data="running" if running else self.phase.value))

    def publish_result(self, d):
        self.pub_result.publish(String(data=json.dumps(d)))

    def publish_point(self, T):
        m = PointStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.pelvis_frame
        m.point.x, m.point.y = float(T[0]), float(T[1])
        self.pub_point.publish(m)


def main():
    rclpy.init()
    node = H2LocalNavigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:                      # the controller keeps the last cmd_vel forever
            for _ in range(5):
                node.pub_cmd.publish(Twist())
            node.pub_head.publish(Float64(data=float("nan")))
        except Exception:
            pass
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()