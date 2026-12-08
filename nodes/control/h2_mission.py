#!/usr/bin/env python3
"""
h2_mission.py - the bin/tray transfer as one sequence of steps, run by h2_orchestrator.py.

No ROS in this file: each step is a generator that yields while it waits, and Mission.tick() advances it once per
control tick. The node passes itself as `io` (mux, head, cmd_vel, TF, perception, navigators, the sequencer
process), so the whole sequence is tested without ROS (tests/orchestrator/test_h2_mission.py).

  step          does                                                          ends when
  nav_to_box    walk mode, head 0, target klt_box, h2_local_navigator         navigator succeeded
  to_balance    1 s, still -> balance -> head_pickup (camera on the box)      head there
  pickup        box seen -> H2_pickup_sequencer.py                            sequencer at 'hold' (box up)
  to_freebox    head 0 -> 1 s, still -> freebox -> pickup sequencer stopped   freebox drives
  back_off_box  straight back back_off_box_m with the box (freebox)           distance reached
  target_ws     /active_target workstation: FoundationPose relaunched         fp_launcher reports ready
  nav_to_table  h2_arrival_navigator                                          navigator succeeded
  place_arm     still -> sequencer --place-only --wait, freebox still drives  sequencer at 'hold' (flag 1)
  place         1 s, still -> balance -> /sequencer_cmd place                 sequencer at 'done' (arms down)
  to_walk       1 s, still -> walk -> place sequencer stopped                 walk drives
  back_off      straight back back_off_m at back_off_v                        distance reached

A failure, timeout or cancel stops the robot (zero cmd_vel), cancels a running navigator and releases the head.
The active controller keeps holding the robot; a running sequencer keeps the arms where they are.
"""
import math

STEPS = ("nav_to_box", "to_balance", "pickup", "to_freebox", "back_off_box", "target_ws", "nav_to_table",
         "place_arm", "place", "to_walk", "back_off")

DEFAULTS = dict(                # times in sim s (use_sim_time)
    fp_managed=True,            # fp_launcher.py (apt2) relaunches FoundationPose per /active_target and reports ready
    fp_timeout_s=180.0,         # ... within this. fp_managed false: relaunch by hand; then the soft wait for a pose
    box_wait_s=20.0,            # valid box pose: optional before the approach (it scans), required before the pickup
    still_s=1.0,                # standing still this long before every controller switch ...
    still_timeout_s=1.5,        # ... or switch anyway this long after the check started (warned; it can vibrate)
    pickup_wait_s=1.0,          # standing in front of the box this long after the navigator, before balance
                                #   (sim s: ~5 s wall clock at a real-time factor of 0.2)
    switch_wait_s=1.0,          # the same before every other controller switch (freebox, balance to place, walk)
    head_pickup=0.45,           # rad, head for the pickup (26 deg down, camera on the box)
    head_tol=0.05, head_timeout_s=5.0,
    switch_timeout_s=5.0,       # mux: requested -> forwarding
    service_timeout_s=10.0,
    nav_timeout_s=240.0,        # each navigator run (they give up by themselves after 180 s)
    pickup_args="",             # extra H2_pickup_sequencer.py arguments, e.g. "--box-mass 3"
    place_args="--place-only --wait --grip-squeeze 0.0",
    pickup_timeout_s=180.0,     # sequencer start -> 'hold'
    seq_start_timeout_s=30.0,   # place run start -> 'hold'
    flag_settle_s=0.5,          # place run publishing (load_expected True) before the switch to balance
    place_timeout_s=120.0,      # /sequencer_cmd place -> 'done'
    back_off_box_m=1.0,         # m, back from the pickup table with the box (freebox)
    back_off_m=0.5, back_off_v=0.2,   # m back from the place table; m/s (the policies need >= 0.2 m/s)
    back_off_lead=0.03,         # m, stop this early: the robot runs on after the stop
)


WAIT_LOG_S = 10.0           # sim s between [WAIT] lines of a long wait


class Failed(Exception):
    pass


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Mission:
    def __init__(self, io):
        self.io, self.p = io, None
        self.state, self.step, self.gen, self.nav = "idle", None, None, None

    # ── control ──────────────────────────────────────────────────────────────

    def start(self, p, first=STEPS[0]):
        if self.state == "running":
            return False, f"already running ({self.step}): cancel first"
        if first not in STEPS:
            return False, f"unknown step '{first}' - steps: {', '.join(STEPS)}"
        self.p, self.nav, self.gen = p, None, self.run(STEPS.index(first))
        self.set("running", first, "started")
        return True, f"started at {first}"

    def cancel(self):
        if self.state != "running":
            return False, f"not running ({self.state})"
        self.abort("cancelled", "cancelled by request")
        return True, "cancelled: robot stopped, the active controller keeps holding it"

    def tick(self):
        if self.state != "running":
            return
        try:
            next(self.gen)
        except StopIteration:
            pass
        except Failed as e:
            self.abort("failed", str(e))

    def run(self, first):
        t_run = self.io.now()
        if STEPS[first] != "place":                 # place carries on with the sequencer place_arm started;
            yield from self.seq_kill()              # anything older must not publish /arm_targets
        for i in range(first, len(STEPS)):
            t0 = self.io.now()
            self.set("running", STEPS[i], f"step {i + 1}/{len(STEPS)}")
            yield from getattr(self, STEPS[i])()
            self.io.log(f"[STEP] {STEPS[i]} done after {self.io.now() - t0:.1f}s")
        self.set("done", None, f"box placed, robot backed off ({self.io.now() - t_run:.0f}s)")

    def set(self, state, step, detail):
        self.state, self.step = state, step
        self.io.log(f"[MISSION] {state}" + (f" | {step}" if step else "") + f" | {detail}",
                    {"failed": "error", "cancelled": "warn"}.get(state, "info"))
        self.io.status(state, step, detail)

    def abort(self, state, why):
        io = self.io
        if self.nav:
            io.nav_call(self.nav, "cancel")
            self.nav = None
        io.stop()
        io.head(None)
        if io.seq_alive():
            why += " | the sequencer still runs (it holds the arms)"
        self.gen = None
        self.set(state, self.step, why)

    # ── waiting ──────────────────────────────────────────────────────────────

    def wait(self, cond, timeout, why, soft=False, repeat=None, period=1.0, what=None):
        """Yield until cond(). After `timeout` raise Failed(why), or with soft log it and return False.
        repeat() runs at once and then every `period` s while waiting. With `what`: a [WAIT] line every
        WAIT_LOG_S while it waits and an [OK] line when it passed after a wait."""
        io = self.io
        t0 = t1 = t_log = io.now()
        if repeat:
            repeat()
        while not cond():
            now = io.now()
            if what and now - t_log >= WAIT_LOG_S:
                io.log(f"[WAIT] {what}: {now - t0:.0f}/{timeout:.0f}s")
                t_log = now
            if now - t0 > timeout:
                msg = f"{why() if callable(why) else why} ({timeout:.0f}s)"
                if not soft:
                    raise Failed(msg)
                io.log(f"[WAIT] {msg} - going on", "warn")
                return False
            if repeat and now - t1 >= period:
                repeat()
                t1 = now
            yield
        if what and io.now() - t0 >= 0.5:
            io.log(f"[OK] {what} after {io.now() - t0:.1f}s")
        return True

    def sleep(self, s):
        t0 = self.io.now()
        while self.io.now() - t0 < s:
            yield

    def switch(self, mode):
        io = self.io
        if io.forwarding() == mode:
            return
        io.log(f"[MODE] switching '{io.forwarding()}' -> '{mode}'")
        t0 = io.now()
        yield from self.wait(lambda: io.forwarding() == mode, self.p.switch_timeout_s,
                             lambda: f"the mux did not switch to '{mode}' (forwarding '{io.forwarding()}'): "
                                     f"is that controller running with --standby?", repeat=lambda: io.mode(mode))
        io.log(f"[MODE] '{mode}' drives the robot ({io.now() - t0:.2f}s)")

    def settle(self, s):
        """Before a controller switch: zero cmd_vel, stand s seconds, then until still."""
        self.io.log(f"[SETTLE] standing {s:.0f}s, then until still (at most {self.p.still_timeout_s:.0f}s)")
        self.io.stop()
        yield from self.sleep(s)
        yield from self.still()

    def still(self):
        self.io.stop()
        yield from self.wait(lambda: self.io.still_for() >= self.p.still_s, self.p.still_timeout_s,
                             "the robot is not standing still", soft=True, what="robot standing still")

    def head_to(self, q):
        io = self.io
        io.head(q)
        yield from self.wait(lambda: abs(io.head_q() - q) <= self.p.head_tol, self.p.head_timeout_s,
                             lambda: f"head at {io.head_q():+.2f} rad, not {q:+.2f}", soft=True,
                             what=f"head at {q:+.2f} rad")

    def target(self, name):
        io = self.io
        io.target(name)
        if self.p.fp_managed:
            yield from self.wait(lambda: self.fp_ready(name), self.p.fp_timeout_s,
                                 lambda: f"FoundationPose not ready for '{name}' (status '{io.fp_status()}'): is "
                                         f"fp_launcher.py running on apt2, with /foundationpose_status bridged?",
                                 what=f"FoundationPose ready for '{name}'")

    def fp_ready(self, name):
        s = self.io.fp_status()
        if s.startswith(f"{name}:failed"):
            raise Failed(f"FoundationPose: {s}")
        return s == f"{name}:ready"

    def seen(self, name, since):
        t = self.io.seen(name)
        return t is not None and t >= since

    def navigate(self, name):
        io, p = self.io, self.p
        yield from self.wait(lambda: io.nav_ready(name), p.service_timeout_s, f"{name} is not running (no ~/start)")
        n0, r0 = io.nav_status(name)[0], io.nav_result(name)[0]
        fut = io.nav_call(name, "start")
        yield from self.wait(fut.done, p.service_timeout_s, f"{name}/start did not answer")
        res = fut.result()
        if not res.success:
            raise Failed(f"{name} refused to start: {res.message}")
        io.log(f"[NAV] {name}: {res.message}")
        self.nav = name
        yield from self.wait(lambda: io.nav_status(name)[0] > n0 and io.nav_status(name)[1] in ("succeeded", "failed"),
                             p.nav_timeout_s, f"{name} did not finish", what=f"{name} to finish")
        outcome = io.nav_status(name)[1]
        yield from self.wait(lambda: io.nav_result(name)[0] > r0, 2.0, f"no {name}/result", soft=True)
        self.nav = None
        io.nav_call(name, "cancel")                 # back to idle: a finished navigator keeps holding the head
        result = io.nav_result(name)[1]
        if outcome == "failed":
            raise Failed(f"{name} failed: {result.get('reason', result)}")
        io.log(f"[NAV] {name} succeeded: {result}")

    # ── the sequencer process ────────────────────────────────────────────────

    def seq_at(self, phase):
        io = self.io
        if not io.seq_alive():
            raise Failed(f"the sequencer exited (last phase '{io.seq_phase()}'):\n{io.seq_tail()}")
        return io.seq_phase() == phase

    def seq_kill(self):
        io = self.io
        if not io.seq_alive():
            return
        io.seq_stop()
        if not (yield from self.wait(lambda: not io.seq_alive(), 5.0, "the sequencer ignored SIGINT", soft=True)):
            io.seq_stop(force=True)

    def sequencer(self, args, phase, timeout):
        io = self.io
        yield from self.seq_kill()
        yield from self.wait(lambda: io.arm_publishers() == 0, self.p.service_timeout_s,
                             lambda: f"{io.arm_publishers()} other publisher(s) on /arm_targets (a sequencer or IK "
                                     f"node started by hand?): stop them")
        io.seq_start(args)
        yield from self.wait(lambda: self.seq_at(phase), timeout,
                             lambda: f"the sequencer did not reach '{phase}' (at '{io.seq_phase()}')",
                             what=f"sequencer at '{phase}'")

    # ── steps ────────────────────────────────────────────────────────────────

    def nav_to_box(self):
        io = self.io
        yield from self.switch("walk")
        yield from self.head_to(0.0)                # start from a straight head; the navigator aims it later
        yield from self.target("klt_box")
        t0 = io.now()
        yield from self.wait(lambda: self.seen("klt_box", t0), self.p.box_wait_s,
                             "no box pose yet: the navigator scans for it", soft=True, what="box pose")
        io.head(None)                               # the navigator aims the head from here
        yield from self.navigate("h2_local_navigator")

    def to_balance(self):
        yield from self.settle(self.p.pickup_wait_s)
        yield from self.switch("balance")
        yield from self.head_to(self.p.head_pickup)

    def pickup(self):
        io, p = self.io, self.p
        yield from self.target("klt_box")
        t0 = io.now()
        yield from self.wait(lambda: self.seen("klt_box", t0), p.box_wait_s, "FoundationPose does not see the box",
                             what="box pose")
        yield from self.sequencer(p.pickup_args, "hold", p.pickup_timeout_s)

    def to_freebox(self):
        yield from self.head_to(0.0)                # the free-box policy was trained with the head at 0
        yield from self.settle(self.p.switch_wait_s)
        yield from self.switch("freebox")
        yield from self.seq_kill()

    def target_ws(self):
        io, p = self.io, self.p
        io.stop()
        io.head(0.0)
        t0 = io.now()
        yield from self.target("workstation")
        if not p.fp_managed:
            io.log("[TARGET] fp_managed is off: relaunch FoundationPose with the workstation mesh now", "warn")
            yield from self.wait(lambda: self.seen("workstation", t0), p.fp_timeout_s, "no workstation pose", soft=True,
                                 what="workstation pose")

    def nav_to_table(self):
        yield from self.switch("freebox")
        yield from self.target("workstation")
        self.io.head(None)
        yield from self.navigate("h2_arrival_navigator")

    def place_arm(self):
        p = self.p
        self.io.head(0.0)
        yield from self.still()
        yield from self.sequencer(p.place_args, "hold", p.seq_start_timeout_s)    # freebox still drives
        yield from self.sleep(p.flag_settle_s)      # load_expected True reaches the balance controller first

    def place(self):
        io, p = self.io, self.p
        yield from self.settle(p.switch_wait_s)
        yield from self.switch("balance")
        yield from self.wait(lambda: not self.seq_at("hold"), p.service_timeout_s,
                             "the sequencer stayed in 'hold' after /sequencer_cmd place",
                             repeat=lambda: io.seq_cmd("place"))
        io.log("[SEQ] /sequencer_cmd place sent: lower, unload, wide, home")
        yield from self.wait(lambda: self.seq_at("done"), p.place_timeout_s,
                             lambda: f"the sequencer did not reach 'done' (at '{io.seq_phase()}')",
                             what="sequencer at 'done'")

    def to_walk(self):
        yield from self.settle(self.p.switch_wait_s)
        yield from self.switch("walk")
        yield from self.seq_kill()

    def back_off_box(self):
        self.io.head(0.0)
        yield from self.walk_back(self.p.back_off_box_m)

    def back_off(self):
        self.io.head(0.0)
        yield from self.walk_back(self.p.back_off_m)

    def walk_back(self, dist):
        io, p = self.io, self.p
        yield from self.still()
        o0, t0 = io.pelvis(), io.now()
        io.log(f"[BACK] walking {dist:.2f} m back at {p.back_off_v:.2f} m/s ({'odometry' if o0 else 'timed'})")

        def back():                                 # m moved backwards along the start heading
            o = io.pelvis()
            if o0 is None or o is None:
                return p.back_off_v * (io.now() - t0)   # no odometry: on time
            return -(math.cos(o0[2]) * (o[0] - o0[0]) + math.sin(o0[2]) * (o[1] - o0[1]))
        yield from self.wait(lambda: back() >= dist - p.back_off_lead, 3 * dist / p.back_off_v + 5.0,
                             lambda: f"backed off only {back():.2f} of {dist} m",
                             repeat=lambda: io.cmd_vel(-p.back_off_v), period=0.0, what=f"{dist:.2f} m back")
        d = back()
        io.stop()
        yield from self.still()
        io.log(f"[BACK] {back():.2f} m back (odometry)" if o0 and io.pelvis() else
               f"[BACK] ~{d:.2f} m back (timed: no odometry)")
