"""h2_mission.py against a fake robot, mux, perception, navigators and sequencer (no ROS needed).

  python3 -m pytest tests/orchestrator -q
"""
import math
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "nodes", "control"))
from h2_mission import DEFAULTS, STEPS, Mission  # noqa: E402

NAVS = ("h2_local_navigator", "h2_arrival_navigator")
PICKUP = ((1.0, "wide"), (3.0, "standoff"), (6.0, "pinch"), (8.0, "tilt"), (9.0, "carry"), (12.0, "hold"))
PLACE = ((0.1, "lower"), (5.0, "unload"), (7.0, "wide"), (8.0, "home"), (9.0, "done"))
PLACE_ARGS = DEFAULTS["place_args"]


def phase_at(table, el):
    return next((ph for t, ph in reversed(table) if el >= t), None)


class Fut:
    def __init__(self, success=True, message="ok"):
        self._r = SimpleNamespace(success=success, message=message)

    def done(self):
        return True

    def result(self):
        return self._r


class World:
    """The io interface of h2_mission, backed by a fake world that World.step() advances."""

    def __init__(self, **kw):
        self.t, self.dt = 0.0, 0.1
        self.fwd, self.req, self.t_req = "walk", None, 0.0
        self.controllers = {"walk", "balance", "freebox"}
        self.q_head, self.head_goal = 0.0, None
        self.x = self.y = self.yaw = self.vx = 0.0
        self.t_moved, self.jitter, self.odom = 0.0, False, True
        self.tgt, self.t_tgt, self.fp_delay, self.fp_fail = None, 0.0, 3.0, None
        self.visible = {"klt_box": True, "workstation": True}
        self.seen_t = {}
        self.navs = {n: dict(status=(1, "idle"), result=(0, {}), t_end=None) for n in NAVS}
        self.nav_plan = {"h2_local_navigator": ("succeeded", 20.0), "h2_arrival_navigator": ("succeeded", 30.0)}
        self.seq, self.seq_die_at, self.drop_place, self.extra_arm_pub = None, None, 0, 0
        self.events, self.logs = [], []
        self.__dict__.update(kw)

    # io
    def now(self):
        return self.t

    def log(self, msg, level="info"):
        self.logs.append((level, msg))

    def status(self, state, step, detail):
        self.events.append(("status", state, step, detail, self.t))

    def mode(self, name):
        if name != self.req:
            self.events.append(("mode", name, self.fwd, self.seq_phase(), round(self.q_head, 3), self.t))
            self.req, self.t_req = name, self.t

    def forwarding(self):
        return self.fwd

    def head(self, q):
        self.head_goal = q

    def head_q(self):
        return self.q_head

    def stop(self):
        self.vx = 0.0
        self.events.append(("stop",))

    def cmd_vel(self, vx):
        self.vx = vx

    def pelvis(self):
        return (self.x, self.y, self.yaw) if self.odom else None

    def still_for(self):
        return 0.0 if self.jitter else self.t - self.t_moved

    def target(self, name):
        if name != self.tgt:
            self.events.append(("target", name, round(self.x, 3), self.fwd))
            self.tgt, self.t_tgt = name, self.t

    def fp_up(self):
        return self.tgt is not None and self.fp_fail != self.tgt and self.t - self.t_tgt >= self.fp_delay

    def fp_status(self):
        if self.tgt is None:
            return "none:idle"
        if self.fp_fail == self.tgt:
            return f"{self.tgt}:failed: engine load failed"
        return f"{self.tgt}:{'ready' if self.fp_up() else 'starting'}"

    def seen(self, name):
        return self.seen_t.get(name)

    def nav_ready(self, n):
        return True

    def nav_call(self, n, what):
        self.events.append(("nav", n, what))
        s = self.navs[n]
        s["status"] = (s["status"][0] + 1, "running" if what == "start" else "idle")
        s["t_end"] = self.t + self.nav_plan[n][1] if what == "start" else None
        return Fut(True, "started" if what == "start" else "Cancelled.")

    def nav_status(self, n):
        return self.navs[n]["status"]

    def nav_result(self, n):
        return self.navs[n]["result"]

    def arm_publishers(self):
        return int(self.seq_alive()) + self.extra_arm_pub

    def seq_start(self, args):
        self.events.append(("seq_start", args, self.fwd, round(self.q_head, 3)))
        self.seq = dict(args=args, t0=self.t, phase=None, alive=True, place_t=None)

    def seq_alive(self):
        return bool(self.seq and self.seq["alive"])

    def seq_phase(self):
        return self.seq["phase"] if self.seq else None

    def seq_tail(self):
        return "Traceback (most recent call last)\nRuntimeError: Timed out waiting for ['/target_pose_left']"

    def seq_stop(self, force=False):
        self.events.append(("seq_stop", force, self.fwd))
        if self.seq:
            self.seq["alive"] = False

    def seq_cmd(self, cmd):
        self.events.append(("seq_cmd", cmd, self.fwd))
        s = self.seq
        if self.drop_place:
            self.drop_place -= 1
        elif s and s["alive"] and s["phase"] == "hold" and "--place-only" in s["args"] and s["place_t"] is None:
            s["place_t"] = self.t

    # the world
    def step(self):
        self.t += self.dt
        if self.req and self.req != self.fwd and self.req in self.controllers and self.t - self.t_req >= 0.04:
            self.fwd = self.req
            self.events.append(("fwd", self.fwd, self.seq_phase()))
        if self.head_goal is not None:
            self.q_head += max(-0.05, min(0.05, self.head_goal - self.q_head))     # 0.5 rad/s
        if self.vx:
            self.x += self.vx * self.dt * math.cos(self.yaw)
            self.y += self.vx * self.dt * math.sin(self.yaw)
            self.t_moved = self.t
        for n, s in self.navs.items():
            if s["t_end"] is not None:
                self.t_moved = self.t                                             # walking
                if self.t >= s["t_end"]:
                    out = self.nav_plan[n][0]
                    s["status"] = (s["status"][0] + 1, out)
                    s["result"] = (s["result"][0] + 1, {"outcome": out, **({"reason": "fake reason"}
                                                                           if out == "failed" else {})})
                    s["t_end"] = None
                    self.events.append(("nav_end", n, self.t))
        if self.fp_up() and self.visible.get(self.tgt):
            self.seen_t[self.tgt] = self.t
        s = self.seq
        if s and s["alive"]:
            el = self.t - s["t0"]
            if "--place-only" in s["args"]:
                s["phase"] = (("hold" if el >= 1.0 else None) if s["place_t"] is None
                              else phase_at(PLACE, self.t - s["place_t"]) or "hold")
            else:
                s["phase"] = phase_at(PICKUP, el)
            if self.seq_die_at is not None and el >= self.seq_die_at:
                s["alive"] = False

    # helpers for the tests
    def ev(self, kind):
        return [e for e in self.events if e[0] == kind]

    def index(self, event):
        return self.events.index(event)

    def detail(self):
        return self.ev("status")[-1][3]


def run(w, first=STEPS[0], t_max=3000.0, **kw):
    m = Mission(w)
    ok, msg = m.start(SimpleNamespace(**{**DEFAULTS, **kw}), first)
    assert ok, msg
    while m.state == "running" and w.t < t_max:
        m.tick()
        w.step()
    return m


def test_full_run():
    w = World()
    m = run(w)
    assert m.state == "done", w.detail()
    assert [e[1] for e in w.ev("mode")] == ["balance", "freebox", "balance", "walk"]
    assert [e[1] for e in w.ev("target")] == ["klt_box", "workstation"]
    assert [e[1:] for e in w.ev("nav")] == [("h2_local_navigator", "start"), ("h2_local_navigator", "cancel"),
                                           ("h2_arrival_navigator", "start"), ("h2_arrival_navigator", "cancel")]
    assert [e[1:3] for e in w.ev("seq_start")] == [("", "balance"), (PLACE_ARGS, "freebox")]
    assert -w.x >= 0.47 and w.vx == 0.0
    assert not w.seq_alive()


def test_pickup_order():
    w = World()
    run(w)
    start = w.ev("seq_start")[0]
    assert start[3] >= DEFAULTS["head_pickup"] - 0.05                       # camera on the box before the sequencer starts
    to_freebox = next(e for e in w.ev("mode") if e[1] == "freebox")
    assert to_freebox[2:4] == ("balance", "hold") and to_freebox[4] <= 0.05   # box up, head straight
    stop = w.ev("seq_stop")[0]
    assert w.index(("fwd", "freebox", "hold")) < w.index(stop) < w.index(w.ev("seq_start")[1])
    assert w.index(w.ev("nav")[1]) < w.index(next(e for e in w.ev("mode") if e[1] == "balance"))


def test_place_order():
    w = World()
    run(w)
    assert w.ev("seq_start")[1][2] == "freebox"           # the place run starts while freebox still drives
    to_balance = [e for e in w.ev("mode") if e[1] == "balance"][1]
    assert to_balance[2:4] == ("freebox", "hold")         # ... and balance takes over once it holds (flag 1)
    assert all(e[2] == "balance" for e in w.ev("seq_cmd"))
    to_walk = next(e for e in w.ev("mode") if e[1] == "walk")
    assert to_walk[2:4] == ("balance", "done")
    assert w.index(("fwd", "walk", "done")) < w.index(w.ev("seq_stop")[-1])


def test_navigator_failure_stops_the_mission():
    w = World(nav_plan={"h2_local_navigator": ("succeeded", 20.0), "h2_arrival_navigator": ("failed", 10.0)})
    m = run(w)
    assert (m.state, m.step) == ("failed", "nav_to_table")
    assert "fake reason" in w.detail()
    assert [e[1] for e in w.ev("mode")] == ["balance", "freebox"]
    assert ("nav", "h2_arrival_navigator", "cancel") in w.events and w.vx == 0.0


def test_navigator_timeout_cancels_it():
    w = World(nav_plan={"h2_local_navigator": ("succeeded", 1e9), "h2_arrival_navigator": ("succeeded", 30.0)})
    m = run(w, nav_timeout_s=30.0)
    assert (m.state, m.step) == ("failed", "nav_to_box") and "did not finish" in w.detail()
    assert w.events[-3][:3] == ("nav", "h2_local_navigator", "cancel")


def test_sequencer_exit_is_reported_with_its_output():
    w = World(seq_die_at=5.0)
    m = run(w)
    assert (m.state, m.step) == ("failed", "pickup")
    assert "the sequencer exited" in w.detail() and "Timed out waiting" in w.detail()


def test_missing_controller():
    w = World(controllers={"walk", "balance"})
    m = run(w)
    assert (m.state, m.step) == ("failed", "to_freebox")
    assert "did not switch to 'freebox'" in w.detail() and "sequencer still runs" in w.detail()


def test_foundationpose_failure():
    w = World(fp_fail="workstation")
    m = run(w)
    assert (m.state, m.step) == ("failed", "target_ws") and "engine load failed" in w.detail()


def test_box_not_seen():
    w = World(visible={"klt_box": False, "workstation": True})
    m = run(w, box_wait_s=5.0)
    assert ("nav", "h2_local_navigator", "start") in w.events      # the approach goes on: the navigator scans
    assert (m.state, m.step) == ("failed", "pickup") and "does not see the box" in w.detail()


def test_other_arm_target_publisher():
    w = World(extra_arm_pub=1)
    m = run(w)
    assert (m.state, m.step) == ("failed", "pickup") and "/arm_targets" in w.detail()
    assert not w.ev("seq_start")


def test_start_at_place_arm():
    w = World(fwd="freebox", tgt="workstation", t_tgt=-10.0)
    m = run(w, first="place_arm")
    assert m.state == "done", w.detail()
    assert w.ev("seq_start")[0][1:3] == (PLACE_ARGS, "freebox")
    assert [e[1] for e in w.ev("mode")] == ["balance", "walk"]


def test_leftover_sequencer_stopped_first():
    w = World(fwd="freebox")
    w.seq = dict(args="", t0=-50.0, phase="hold", alive=True, place_t=None)
    m = run(w, first="place_arm")
    assert m.state == "done"
    assert w.index(w.ev("seq_stop")[0]) < w.index(w.ev("seq_start")[0])


def test_leftover_sequencer_stopped_before_balance():
    w = World()
    w.seq = dict(args="", t0=-50.0, phase="carry", alive=True, place_t=None)     # from a failed run
    run(w, first="to_balance")
    assert w.index(w.ev("seq_stop")[0]) < w.index(w.ev("mode")[0]) and w.ev("mode")[0][1] == "balance"


def test_start_at_place_keeps_the_running_place_sequencer():
    w = World(fwd="freebox")
    w.seq = dict(args=PLACE_ARGS, t0=-5.0, phase="hold", alive=True, place_t=None)
    m = run(w, first="place")
    assert m.state == "done", w.detail()
    assert not w.ev("seq_start") and w.index(("fwd", "walk", "done")) < w.index(w.ev("seq_stop")[0])


def test_place_command_is_repeated():
    w = World(drop_place=2)
    m = run(w)
    assert m.state == "done" and len(w.ev("seq_cmd")) == 3


def test_cancel():
    w = World()
    m = Mission(w)
    m.start(SimpleNamespace(**DEFAULTS))
    while w.navs["h2_local_navigator"]["t_end"] is None:
        m.tick()
        w.step()
    assert m.cancel()[0] and m.state == "cancelled"
    assert w.events[-3:-1] == [("nav", "h2_local_navigator", "cancel"), ("stop",)] and w.head_goal is None
    assert not m.cancel()[0]


def test_start_refused():
    m = Mission(World())
    assert not m.start(SimpleNamespace(**DEFAULTS), "fly")[0]
    assert m.start(SimpleNamespace(**DEFAULTS))[0]
    assert not m.start(SimpleNamespace(**DEFAULTS))[0]


def test_back_off_without_odometry():
    w = World(fwd="walk", odom=False)
    m = run(w, first="back_off")
    assert m.state == "done" and any("timed" in msg for _, msg in w.logs)
    assert -w.x == pytest.approx(DEFAULTS["back_off_m"] - DEFAULTS["back_off_lead"], abs=0.03)


def test_never_still_goes_on_with_a_warning():
    w = World(jitter=True)
    m = run(w)
    assert m.state == "done"
    assert any(lvl == "warn" and "not standing still" in msg for lvl, msg in w.logs)


def test_fp_by_hand():
    w = World()
    w.fp_status = lambda: ""                               # no fp_launcher
    m = run(w, fp_managed=False)
    assert m.state == "done"
    assert any("relaunch FoundationPose" in msg for _, msg in w.logs)


def test_head_straightened_before_the_approach():
    w = World(q_head=0.4)
    m = Mission(w)
    m.start(SimpleNamespace(**DEFAULTS))
    while w.navs["h2_local_navigator"]["t_end"] is None:
        m.tick()
        w.step()
    assert abs(w.q_head) <= DEFAULTS["head_tol"] and w.head_goal is None   # straight, then left to the navigator


def test_wait_after_the_approach():
    w = World()
    run(w)
    t_nav = next(e[2] for e in w.ev("nav_end") if e[1] == "h2_local_navigator")
    t_bal = next(e[5] for e in w.ev("mode") if e[1] == "balance")
    assert t_bal - t_nav >= DEFAULTS["pickup_wait_s"]


def test_back_off_with_the_box_before_the_target_switch():
    w = World()
    run(w)
    _, _, x_ws, fwd = w.ev("target")[1]                 # /active_target workstation
    assert fwd == "freebox" and -x_ws == pytest.approx(DEFAULTS["back_off_box_m"] - DEFAULTS["back_off_lead"], abs=0.03)
    assert -w.x == pytest.approx(DEFAULTS["back_off_box_m"] + DEFAULTS["back_off_m"] - 2 * DEFAULTS["back_off_lead"], abs=0.05)


def test_wait_before_every_switch():
    w = World()
    run(w)
    starts = {e[2]: e[4] for e in w.ev("status") if e[1] == "running" and e[3].startswith("step")}
    req = [e for e in w.ev("mode")]
    for (mode, step), e in zip((("balance", "to_balance"), ("freebox", "to_freebox"), ("balance", "place"),
                                ("walk", "to_walk")), req):
        wait = DEFAULTS["pickup_wait_s"] if step == "to_balance" else DEFAULTS["switch_wait_s"]
        assert e[1] == mode and e[5] - starts[step] >= wait, (step, e[5] - starts[step])


def test_vibrating_robot_switches_after_the_still_timeout():
    w = World(jitter=True)                                # never still
    run(w)
    starts = {e[2]: e[4] for e in w.ev("status") if e[1] == "running" and e[3].startswith("step")}
    walk = next(e for e in w.ev("mode") if e[1] == "walk")
    assert walk[5] - starts["to_walk"] == pytest.approx(DEFAULTS["switch_wait_s"] + DEFAULTS["still_timeout_s"], abs=0.25)
