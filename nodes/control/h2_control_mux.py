#!/usr/bin/env python3
"""
h2_control_mux.py - exactly ONE controller commands the robot at any time.

Forwards the ACTIVE controller's JointState to /joint_command and drops the others, so a handover
can never have two controllers fighting over the joints. Switch with std_msgs/String on /control_mode.

  /control_mode_active      latched: the REQUESTED mode (controllers started with --standby listen to it)
  /control_mode_forwarding  latched: the mode actually forwarded now; the switch is done when it equals the request

The OLD controller keeps commanding until the NEW one sends its first command - the robot is never
uncommanded. Unknown mode names are rejected (logged, nothing changes). A requested controller that
sends nothing for 2 s is reported every second until it does.

Default sources:
  balance = /joint_command_balance   H2_balance_controller.py           pickup / place (IK arms)
  freebox = /joint_command_freebox   h2_fullbody_freebox_controller.py  walking WITH the box
  walk    = /joint_command_walk      h2_fullbody_controller.py          walking without a box (arms down)

  python3 h2_control_mux.py --initial walk
  ros2 topic pub --once /control_mode std_msgs/msg/String "{data: balance}"

Options: --initial NAME|none (default balance)   --out /joint_command   --mode-topic /control_mode
         --source NAME=TOPIC (repeatable; replaces ALL the defaults)
"""
import argparse
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String

SIM_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                     history=HistoryPolicy.KEEP_ALL)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)

DEFAULT_SOURCES = {"balance": "/joint_command_balance",
                   "freebox": "/joint_command_freebox",
                   "walk": "/joint_command_walk"}
PENDING_WARN_S = 2.0   # wall s; warn while a requested controller has sent nothing for this long


class ControlMux(Node):
    def __init__(self, sources: dict, out: str, initial: str, mode_topic: str):
        super().__init__("h2_control_mux")
        self.sources = sources
        self.active = self.requested = initial   # forwarded now / asked for (active on its first message)
        self.t_request = None                    # wall time of a pending request
        self.count = dict.fromkeys(sources, 0)
        self.pub = self.create_publisher(JointState, out, SIM_QOS)
        self.req_pub = self.create_publisher(String, mode_topic + "_active", LATCHED)
        self.fwd_pub = self.create_publisher(String, mode_topic + "_forwarding", LATCHED)
        for name, topic in sources.items():
            self.create_subscription(JointState, topic, lambda m, n=name: self.on_cmd(n, m), SIM_QOS)
        self.create_subscription(String, mode_topic, self.on_mode, 10)
        self.create_timer(1.0, self.check_pending)
        self.req_pub.publish(String(data=initial))
        self.fwd_pub.publish(String(data=initial))
        self.get_logger().info(f"sources {sources} -> {out} | active: '{initial}' | switch: {mode_topic}")

    def on_mode(self, msg: String):
        new = msg.data.strip().lower()
        if new not in self.sources:
            self.get_logger().error(f"[SWITCH] unknown mode '{new}' ignored - known: {list(self.sources)}")
            return
        if new == self.requested:
            return
        self.requested = new
        self.req_pub.publish(String(data=new))                 # latched: tells the controllers
        if new == self.active:                                 # a pending switch was cancelled
            self.t_request = None
            self.get_logger().info(f"[SWITCH] back to '{new}' (still forwarding it)")
        else:
            self.t_request = time.monotonic()
            self.get_logger().info(f"[SWITCH] requested '{new}' - '{self.active}' keeps commanding until "
                                   f"'{new}' sends its first command")

    def on_cmd(self, name: str, msg: JointState):
        if name == self.requested and name != self.active:
            waited = time.monotonic() - self.t_request
            self.get_logger().info(f"[SWITCH] '{self.active}' -> '{name}' now ({waited:.2f}s after the request; "
                                   f"forwarded so far: {self.count})")
            self.active, self.t_request = name, None
            self.fwd_pub.publish(String(data=name))
        if name == self.active:
            self.count[name] += 1
            self.pub.publish(msg)

    def check_pending(self):
        if self.t_request is not None and time.monotonic() - self.t_request > PENDING_WARN_S:
            self.get_logger().warn(f"[SWITCH] '{self.requested}' requested {time.monotonic() - self.t_request:.0f}s "
                                   f"ago, nothing on {self.sources[self.requested]} yet - is it running? "
                                   f"'{self.active}' still commanding")


def main():
    p = argparse.ArgumentParser(description="joint_command mux: one active controller at a time")
    p.add_argument("--source", action="append", default=None, help="NAME=TOPIC, repeatable (replaces the defaults)")
    p.add_argument("--out", default="/joint_command")
    p.add_argument("--initial", default="balance")
    p.add_argument("--mode-topic", default="/control_mode")
    a, _ = p.parse_known_args()
    sources = dict(DEFAULT_SOURCES)
    if a.source:
        bad = [s for s in a.source if "=" not in s]
        if bad:
            p.error(f"--source must be NAME=TOPIC, got {bad}")
        sources = {k.strip().lower(): v for k, v in (s.split("=", 1) for s in a.source)}
    initial = a.initial.strip().lower()
    if initial not in sources and initial != "none":
        p.error(f"--initial '{initial}' is not a source {list(sources)} or 'none'")
    rclpy.init()
    node = ControlMux(sources, a.out, initial, a.mode_topic)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
