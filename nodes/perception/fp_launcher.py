#!/usr/bin/env python3
"""
fp_launcher.py - runs FoundationPose for whatever /active_target names (apt2, inside the Isaac ROS container).

Isaac ROS 4.4 cannot reliably switch the mesh of a running tracker, so a new target means a relaunch:
/active_target changes -> the running launch is stopped (SIGINT to its process group) -> once its nodes have left
the graph, `ros2 launch foundationpose_klt_tracking.launch.py` with that target's mesh and reset_period -> ready
once both FoundationPose nodes report that mesh (their parameter services answer after the node is constructed).
It owns FoundationPose: do not launch it by hand next to it (it refuses to launch while a foreign one runs).

Publishes /foundationpose_status (std_msgs/String, latched, every second):
  "none:idle" | "<target>:starting" | "<target>:ready" | "<target>:failed: <why>"
A failed target stays failed until /active_target changes or this node restarts.
Bridge it to apt-ipc (domain 0 -> 99) for h2_orchestrator.py; /active_target comes the other way already.

  docker exec -it isaac_ros_fp bash        # then, domain 0:
  source /opt/ros/jazzy/setup.bash && cd /workspaces/isaac_ros-dev && python3 fp_launcher.py
"""
import argparse
import os
import signal
import subprocess
import time

import rclpy
from rcl_interfaces.srv import GetParameters
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

WS = "/workspaces/isaac_ros-dev"
TARGETS = {     # per /active_target: what was launched by hand so far
    "klt_box": dict(mesh=f"{WS}/KLT_box/KLT_box_metres.obj", reset_period=2000),
    "workstation": dict(mesh=f"{WS}/workstation/workstation_one.obj", reset_period=5000),
}
FP_NODES = ("foundationpose_node", "foundationpose_tracking_node")
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class FPLauncher(Node):
    def __init__(self, a):
        super().__init__("fp_launcher")
        self.a = a
        self.want = self.target = self.proc = self.t_ok = None
        self.status, self.t_launch, self.ok, self.calls = "none:idle", 0.0, set(), {}
        self.pub = self.create_publisher(String, "/foundationpose_status", LATCHED)
        self.create_subscription(String, "/active_target", self.on_target, 10)
        self.cli = {n: self.create_client(GetParameters, f"/{n}/get_parameters") for n in FP_NODES}
        self.create_timer(1.0, self.tick)
        self.get_logger().info(f"targets {list(TARGETS)} | {a.launch_file} | waiting for /active_target")

    def on_target(self, msg):
        t = msg.data.strip()
        if t in TARGETS:
            self.want = t
        else:
            self.get_logger().warn(f"unknown /active_target '{t}' (known: {list(TARGETS)})", throttle_duration_sec=10.0)

    def set(self, status):
        if status != self.status and ":failed" in status:   # rclpy: one severity per call site
            self.get_logger().error(f"[STATUS] {status}")
        elif status != self.status:
            self.get_logger().info(f"[STATUS] {status}")
        self.status = status

    def tick(self):
        if self.want and self.want != self.target:
            self.relaunch(self.want)
        elif self.proc is not None and self.proc.poll() is not None:
            self.set(f"{self.target}:failed: the launch exited (code {self.proc.returncode}), see its output above")
            self.proc = None
        elif self.status == f"{self.target}:starting":
            self.check_ready()
        self.pub.publish(String(data=self.status))

    # ── launch ───────────────────────────────────────────────────────────────

    def relaunch(self, target):
        self.stop_launch()
        self.target, self.ok, self.calls, self.t_ok = target, set(), {}, None
        t0 = time.monotonic()
        while self.running_fp():                    # our old nodes leaving the graph, or someone else's
            if time.monotonic() - t0 > self.a.gone_timeout:
                return self.set(f"{target}:failed: FoundationPose is already running ({', '.join(self.running_fp())}; "
                                f"started by hand?): stop it, fp_launcher starts its own")
            time.sleep(0.5)
        cfg = TARGETS[target]
        cmd = ["ros2", "launch", self.a.launch_file, f"mesh_file_path:={cfg['mesh']}",
               f"reset_period:={cfg['reset_period']}"]
        self.get_logger().info(f"[LAUNCH] {' '.join(cmd)}")
        self.proc = subprocess.Popen(cmd, cwd=os.path.dirname(self.a.launch_file), start_new_session=True)
        self.t_launch = time.monotonic()
        self.set(f"{target}:starting")

    def running_fp(self):
        return [n for n, _ in self.get_node_names_and_namespaces() if n in FP_NODES]

    def stop_launch(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        if p.poll() is None:
            self.get_logger().info(f"[LAUNCH] stopping the {self.target} launch")
            for sig, wait_s in ((signal.SIGINT, 15.0), (signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
                try:
                    os.killpg(p.pid, sig)
                    p.wait(wait_s)
                    break
                except subprocess.TimeoutExpired:
                    continue
                except ProcessLookupError:
                    break
        try:
            os.killpg(p.pid, signal.SIGKILL)        # anything of that launch still alive (the container)
        except ProcessLookupError:
            pass

    # ── ready check ──────────────────────────────────────────────────────────

    def check_ready(self):
        mesh, now = TARGETS[self.target]["mesh"], time.monotonic()
        for n, cli in self.cli.items():
            if n in self.ok:
                continue
            fut, t0 = self.calls.pop(n, (None, 0.0))
            if fut is not None and fut.done():
                res = fut.result()
                got = res.values[0].string_value if res is not None and res.values else ""
                if got == mesh:
                    self.ok.add(n)
                    continue
                self.get_logger().warn(f"/{n} has mesh '{got}', expected '{mesh}'", throttle_duration_sec=5.0)
            elif fut is not None and now - t0 <= 5.0:
                self.calls[n] = (fut, t0)           # still waiting for the answer
                continue
            if cli.service_is_ready():              # ask (again)
                self.calls[n] = (cli.call_async(GetParameters.Request(names=["mesh_file_path"])), now)
        if len(self.ok) == len(FP_NODES):
            self.t_ok = self.t_ok or now
            if now - self.t_ok >= self.a.ready_delay:
                self.set(f"{self.target}:ready")
        elif now - self.t_launch > self.a.ready_timeout:
            self.stop_launch()                      # a half-started FoundationPose must not keep the GPU
            self.set(f"{self.target}:failed: not up after {self.a.ready_timeout:.0f}s (nodes with the mesh: "
                     f"{sorted(self.ok) or 'none'})")


def main():
    p = argparse.ArgumentParser(description="FoundationPose per /active_target, relaunched on a change")
    p.add_argument("--launch-file", default=f"{WS}/foundationpose_klt_tracking.launch.py")
    p.add_argument("--ready-timeout", type=float, default=180.0, help="s from the launch to both nodes up")
    p.add_argument("--ready-delay", type=float, default=2.0, help="s after both nodes report the mesh")
    p.add_argument("--gone-timeout", type=float, default=15.0, help="s for the old nodes to leave the graph")
    a = p.parse_args()
    rclpy.init()
    node = FPLauncher(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_launch()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
