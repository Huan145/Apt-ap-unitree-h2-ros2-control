#!/usr/bin/env python3
"""
h2_orchestrator.py - runs the whole bin/tray transfer in Isaac Sim. The steps are in h2_mission.py.

It drives the nodes that already run, only through their own interfaces:
  h2_control_mux.py        /control_mode, then waits for /control_mode_forwarding
  h2_local_navigator.py,   ~/start; ~/cancel after it finished too (a finished navigator keeps holding the head);
  h2_arrival_navigator.py  latched ~/status and ~/result
  H2_pickup_sequencer.py   started here per run (pickup, then --place-only --wait) with this python, followed on
                           the latched /sequencer_phase, /sequencer_cmd place; its output is printed as "[seq] ..."
  perception               /active_target (1 Hz), /foundationpose_status from fp_launcher.py on apt2,
                           /tracking/output (a valid detection of the target's size = the target is seen)
  head, base               /head_pitch_cmd at the control rate while the orchestrator owns the head (the
                           navigators aim it while they run), zero /cmd_vel at every stop, the walk back
All times are sim time (use_sim_time): at a real-time factor of 0.2, 10 s here are 50 s on the wall clock.

Run (apt-ipc, in ik_env: the sequencer needs pinocchio and is started with this python):
  conda activate ik_env && source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=99
  python3 h2_orchestrator.py
  ros2 service call /h2_orchestrator/start  std_srvs/srv/Trigger
  ros2 service call /h2_orchestrator/cancel std_srvs/srv/Trigger
  ros2 topic echo /h2_orchestrator/status
  ros2 param set /h2_orchestrator start_at place_arm      # the next start begins at that step
"""
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import threading
from collections import deque
from types import SimpleNamespace as NS

import rclpy
import tf2_ros
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64, String
from std_srvs.srv import Trigger
from vision_msgs.msg import Detection3DArray

from h2_mission import DEFAULTS, STEPS, Mission, wrap

HERE = os.path.dirname(os.path.abspath(__file__))
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
NAVS = ("h2_local_navigator", "h2_arrival_navigator")

PARAMS = dict(
    start_at=STEPS[0],          # first step of the next ~/start
    odom_frame="world",         # fixed frame for the stillness check and the walk back (Isaac Sim: world)
    pelvis_frame="pelvis",
    control_rate_hz=10.0,       # sim time
    fp_status_topic="/foundationpose_status",
    box_size=[0.30, 0.48, 0.15], workstation_size=[0.762, 2.474, 1.050],   # m, as in targets.yaml
    size_tol=0.03,              # m per axis, any order: a /tracking/output detection of that size = target seen
    still_m=0.03, still_deg=2.0, still_w=0.2,   # still: pelvis within these (m, deg) of now, |gyro| below (rad/s)
    python=sys.executable,      # runs the sequencer (pinocchio: ik_env)
    sequencer=os.path.join(HERE, "H2_pickup_sequencer.py"),
    **DEFAULTS,
)


class Orchestrator(Node):
    def __init__(self):
        super().__init__("h2_orchestrator")
        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        for k, v in PARAMS.items():
            self.declare_parameter(k, v)
        self.p = self.params()
        self.mission = Mission(self)
        self.fwd = self.fp = ""
        self.head_goal = self.active = None
        self.q_head, self.gyro, self.ticks = math.nan, 0.0, 0
        self.motion = deque(maxlen=300)              # (t, x, y, yaw, |gyro|) per tick; x is None without TF
        self.seen_t = {}
        self.navs = {n: dict(status=(0, ""), result=(0, {})) for n in NAVS}
        self.seq, self.seq_ph, self.seq_lines = None, None, deque(maxlen=20)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        pub, sub = self.create_publisher, self.create_subscription
        self.pub_mode, self.pub_head = pub(String, "/control_mode", 10), pub(Float64, "/head_pitch_cmd", 10)
        self.pub_vel, self.pub_target = pub(Twist, "/cmd_vel", 10), pub(String, "/active_target", 10)
        self.pub_seq, self.pub_status = pub(String, "/sequencer_cmd", 10), pub(String, "~/status", LATCHED)
        sub(String, "/control_mode_forwarding", lambda m: setattr(self, "fwd", m.data), LATCHED)
        sub(String, self.p.fp_status_topic, lambda m: setattr(self, "fp", m.data), 10)   # republished every second
        sub(String, "/sequencer_phase", self.on_seq_phase, LATCHED)
        sub(Detection3DArray, "/tracking/output", self.on_tracking, qos_profile_sensor_data)
        sub(JointState, "/joint_states", self.on_joints, qos_profile_sensor_data)
        sub(Imu, "/imu", self.on_imu, qos_profile_sensor_data)
        self.cli = {}
        for n in NAVS:
            sub(String, f"/{n}/status", lambda m, n=n: self.bump(n, "status", m.data), LATCHED)
            sub(String, f"/{n}/result", lambda m, n=n: self.bump(n, "result", self.parse(m.data)), LATCHED)
            for what in ("start", "cancel"):
                self.cli[n, what] = self.create_client(Trigger, f"/{n}/{what}")
        self.create_service(Trigger, "~/start", self.on_start)
        self.create_service(Trigger, "~/cancel", self.on_cancel)
        self.create_timer(1.0 / self.p.control_rate_hz, self.tick)
        self.status("idle", None, "waiting for ~/start")
        self.log(f"[INIT] {' -> '.join(STEPS)} | sequencer {self.p.sequencer} with {self.p.python} | FoundationPose "
                 f"{'via fp_launcher' if self.p.fp_managed else 'by hand'} | odometry {self.p.odom_frame}")

    def params(self):
        return NS(**{k: self.get_parameter(k).value for k in PARAMS})

    # ── callbacks ────────────────────────────────────────────────────────────

    @staticmethod
    def parse(s):
        try:
            return json.loads(s)
        except ValueError:
            return {"raw": s}

    def bump(self, nav, key, value):
        self.navs[nav][key] = (self.navs[nav][key][0] + 1, value)

    def on_seq_phase(self, msg):
        d = self.parse(msg.data)
        if self.seq is not None and d.get("pid") == self.seq.pid and d.get("phase") != self.seq_ph:
            self.seq_ph = d.get("phase")
            self.log(f"[SEQ] phase {d.get('n')}: {self.seq_ph}" + (f" ({d['reason']})" if d.get("reason") else ""))

    def on_tracking(self, msg):
        d = msg.detections[0] if msg.detections else None
        if d is None or not d.results:
            return
        p = d.results[0].pose.pose.position
        if not all(map(math.isfinite, (p.x, p.y, p.z))):
            return
        size = sorted((d.bbox.size.x, d.bbox.size.y, d.bbox.size.z))
        hit = [n for n, ref in (("klt_box", self.p.box_size), ("workstation", self.p.workstation_size))
               if max(abs(a - b) for a, b in zip(size, sorted(ref))) <= self.p.size_tol]
        for n in hit:
            self.seen_t[n] = self.now()
        if not hit:
            self.get_logger().info(f"[POSE] detection {size[0]:.3f} x {size[1]:.3f} x {size[2]:.3f} m matches no "
                                   f"target (box_size, workstation_size)", throttle_duration_sec=10.0)

    def on_joints(self, msg):
        if "head_pitch_joint" in msg.name:
            self.q_head = msg.position[msg.name.index("head_pitch_joint")]

    def on_imu(self, msg):
        w = msg.angular_velocity
        self.gyro = math.sqrt(w.x * w.x + w.y * w.y + w.z * w.z)

    def tick(self):
        now = self.now()
        if self.motion and now < self.motion[-1][0] - 1e-6:          # Stop -> Play: the robot was reset
            self.motion.clear()
            if self.mission.state == "running":
                self.mission.abort("failed", "sim time jumped back (Stop/Play): start again")
        self.motion.append((now, *(self.pelvis() or (None, None, None)), self.gyro))
        if self.head_goal is not None:
            self.pub_head.publish(Float64(data=float(self.head_goal)))
        self.ticks += 1
        if self.active and self.ticks % max(1, round(self.p.control_rate_hz)) == 0:
            self.pub_target.publish(String(data=self.active))
        self.mission.tick()

    def on_start(self, req, resp):
        self.p = self.params()
        resp.success, resp.message = self.mission.start(self.p, self.p.start_at)
        return resp

    def on_cancel(self, req, resp):
        resp.success, resp.message = self.mission.cancel()
        return resp

    def shutdown(self):
        if self.mission.state == "running":
            self.mission.abort("cancelled", "the orchestrator was shut down")
        self.stop()
        if self.seq_alive():
            self.seq_stop()
            try:
                self.seq.wait(5.0)
            except subprocess.TimeoutExpired:
                self.seq_stop(force=True)

    # ── io for h2_mission ────────────────────────────────────────────────────

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def log(self, msg, level="info"):
        lg = self.get_logger()                       # rclpy: one severity per call site -> one line per level
        if level == "error":
            lg.error(msg)
        elif level == "warn":
            lg.warning(msg)
        else:
            lg.info(msg)

    def status(self, state, step, detail):
        self.pub_status.publish(String(data=json.dumps(dict(state=state, step=step, detail=detail))))

    def mode(self, name):
        self.pub_mode.publish(String(data=name))

    def forwarding(self):
        return self.fwd

    def head(self, q):
        if q != self.head_goal:
            self.log("[HEAD] " + ("released: a navigator aims it" if q is None else f"{q:+.2f} rad"))
        self.head_goal = q

    def head_q(self):
        return self.q_head

    def stop(self):
        for _ in range(3):                           # the walking controllers keep the last cmd_vel forever
            self.pub_vel.publish(Twist())

    def cmd_vel(self, vx):
        m = Twist()
        m.linear.x = float(vx)
        self.pub_vel.publish(m)

    def pelvis(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.p.odom_frame, self.p.pelvis_frame, Time())
        except tf2_ros.TransformException:
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return t.x, t.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def still_for(self):
        """Seconds the pelvis has stayed within still_m / still_deg of where it is now, with |gyro| < still_w."""
        p, m = self.p, self.motion
        if not m:
            return 0.0
        t1, x1, y1, a1, _ = m[-1]
        t0 = t1
        for t, x, y, a, w in reversed(m):
            if w > p.still_w or (x is not None and x1 is not None and (
                    math.hypot(x - x1, y - y1) > p.still_m or abs(wrap(a - a1)) > math.radians(p.still_deg))):
                break
            t0 = t
        return t1 - t0

    def target(self, name):
        if name != self.active:
            self.log(f"[TARGET] /active_target -> {name}")
            self.active = name
            self.pub_target.publish(String(data=name))

    def fp_status(self):
        return self.fp

    def seen(self, name):
        return self.seen_t.get(name)

    def nav_ready(self, nav):
        return self.cli[nav, "start"].service_is_ready()

    def nav_call(self, nav, what):
        return self.cli[nav, what].call_async(Trigger.Request())

    def nav_status(self, nav):
        return self.navs[nav]["status"]

    def nav_result(self, nav):
        return self.navs[nav]["result"]

    def arm_publishers(self):
        return self.count_publishers("/arm_targets")

    def seq_start(self, args):
        cmd = [self.p.python, "-u", self.p.sequencer, *shlex.split(args)]
        self.log(f"[SEQ] start: {' '.join(cmd)}")
        self.seq_ph, self.seq_lines = None, deque(maxlen=20)
        self.seq = subprocess.Popen(cmd, cwd=os.path.dirname(self.p.sequencer), stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self.echo, args=(self.seq.stdout, self.seq_lines), daemon=True).start()

    @staticmethod
    def echo(out, lines):
        for line in out:
            lines.append(line.rstrip())
            print(f"    [seq] {line.rstrip()}", flush=True)

    def seq_alive(self):
        return self.seq is not None and self.seq.poll() is None

    def seq_phase(self):
        return self.seq_ph

    def seq_tail(self):
        return "\n".join(list(self.seq_lines))

    def seq_stop(self, force=False):
        if self.seq_alive():
            self.log(f"[SEQ] {'kill' if force else 'stop'} pid {self.seq.pid}", "warn" if force else "info")
            os.killpg(self.seq.pid, signal.SIGKILL if force else signal.SIGINT)

    def seq_cmd(self, cmd):
        self.pub_seq.publish(String(data=cmd))


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # Ctrl-C reaches main(): the stop is still sent
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = Orchestrator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, signal.SIG_IGN)
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
