#!/usr/bin/env python3
"""
bridge_probe.py - measure the apt-ipc (domain 99) <-> apt2 (domain 0) domain_bridge link and what
FoundationPose makes of it. Read-only (subscribes, never publishes); wall-clock timing, no sim time.

  apt-ipc:  conda activate ik_env && source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=99
            python3 tools/bridge_probe.py
  apt2:     in the container (domain 0):  python3 /workspaces/isaac_ros-dev/bridge_probe.py --no-images

Every --period s:
  inputs   msg/s, new stamps/s, repeated stamps, frames missing from the stamp sequence (miss%), MB/s,
           longest silence; how many frames had all four inputs (FoundationPose's Selector needs all of
           them with the same stamp)
  box      (with images) box pixels in /segmentation_mask and the box's median depth in /depth, same frame:
           an empty mask or a box beyond FoundationPose's max_depth leaves it nothing to estimate from
  output   /tracking/output rate, new stamps, share without a pose (NaN/empty), how far its stamp lags
           the newest input (sim s), first input -> output delay on this machine's clock (on apt-ipc: the
           whole loop through the bridge and back), and whether the pose changes while the stamp repeats
  network  the busiest NIC's load and the kernel's UDP / IP-reassembly drop counters (host-wide)
Ctrl-C prints the same over the whole run.

--no-images: use it on apt2 unless domain_bridge runs there. Every subscriber on the far side of the
bridge pulls its own copy of each image across the LAN (Fast DDS sends one unicast copy per remote
reader), so there the probe would add as much load as it is measuring.
"""
import argparse
import math
import os
import struct
import time
from collections import Counter, defaultdict

import numpy as np

INPUTS = ('/rgb', '/depth', '/segmentation_mask', '/camera_info')
OUTPUT = '/tracking/output'
KERNEL = ('Udp.RcvbufErrors', 'Udp.InErrors', 'Udp.SndbufErrors', 'Ip.ReasmFails', 'Ip.ReasmTimeout')
SYSCTL = ('core/rmem_max', 'core/rmem_default', 'core/wmem_max', 'core/wmem_default',
          'ipv4/ipfrag_high_thresh', 'ipv4/ipfrag_time')


def cdr_stamp(raw):
    """header.stamp (sec, nanosec) of a serialized message that starts with std_msgs/Header. It follows the
    4-byte CDR encapsulation header, whose 2nd byte is odd for little endian."""
    return struct.unpack_from('<iI' if raw[1] & 1 else '>iI', raw, 4)


def cdr_image(raw):
    """(height, width, encoding, step, data) of a serialized sensor_msgs/Image. CDR aligns each uint32 to 4 bytes
    counted from the end of the encapsulation header."""
    e, o = ('<' if raw[1] & 1 else '>'), 12    # past the encapsulation header and header.stamp

    def u32():
        nonlocal o
        o += -(o - 4) % 4 + 4
        return struct.unpack_from(e + 'I', raw, o - 4)[0]

    n = u32()
    o += n                                      # header.frame_id (o += u32() would read o before u32 moves it)
    h, w, n = u32(), u32(), u32()
    enc, o = bytes(raw[o:o + n - 1]).decode(), o + n + 1    # encoding, then is_bigendian
    step, n = u32(), u32()
    return h, w, enc, step, memoryview(raw)[o:o + n]


def image_array(raw):
    """Rows x width view of a serialized mono8 or 32FC1 image (no copy)."""
    h, w, enc, step, data = cdr_image(raw)
    dt = np.dtype(np.float32 if enc == '32FC1' else np.uint8)
    return np.frombuffer(data, dt, count=h * step // dt.itemsize).reshape(h, -1)[:, :w]


def sec(st):
    return st[0] + st[1] * 1e-9


def q(xs, f):
    """f-quantile of xs (nan if empty)."""
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(f * len(xs)))] if xs else math.nan


def read_int(path):
    try:
        with open(path) as fh:
            return int(fh.read())
    except (OSError, ValueError):
        return None


class Probe:
    """ROS-free bookkeeping: the node feeds arrivals (wall time t, header stamp st), stats() sums them up."""

    def __init__(self, inputs=INPUTS, grace=1.0):
        self.inputs, self.grace = inputs, grace
        self.ev = defaultdict(list)    # topic -> [(t, stamp, bytes, first arrival of this stamp)]
        self.frames = []               # (closed at, inputs that never came, spread s)
        self.out = []                  # (t, new stamp, no pose, lag s, delay s | None, pose moved | None)
        self.restarts = []             # t of each sim Stop/Play
        self.boxes = []                # (t, box pixels in the mask, median box depth m)
        self._reset()

    def _reset(self):
        self.seen = defaultdict(set)   # topic -> stamps
        self.first = {}                # stamp -> first arrival of any input
        self.open = {}                 # stamp -> [first t, last t, topics]: frames still collecting
        self.pending = {}              # stamp -> {topic: image}: mask or depth waiting for its partner
        self.out_seen, self.pose, self.newest = set(), None, None

    def on_image(self, topic, t, st, img):
        """Pair /segmentation_mask and /depth of one frame: box pixels and the box's median depth."""
        f = self.pending.setdefault(st, {})
        f[topic] = img
        if len(f) == 2:
            del self.pending[st]
            m = f['/segmentation_mask'] > 0
            d = f['/depth'][m] if f['/depth'].shape == m.shape else np.empty(0)
            d = d[np.isfinite(d) & (d > 0)]
            self.boxes.append((t, int(m.sum()), float(np.median(d)) if d.size else math.nan))
        for k in list(self.pending)[:-20]:     # a partner that never came
            del self.pending[k]

    def on_input(self, topic, t, st, nbytes):
        if self.newest is not None and sec(st) < self.newest - 1.0:     # sim time started over
            self.restarts.append(t)
            self._reset()
        new = st not in self.seen[topic]
        self.seen[topic].add(st)
        self.ev[topic].append((t, st, nbytes, new))
        self.newest = sec(st) if self.newest is None else max(self.newest, sec(st))
        if st not in self.first:
            self.first[st], self.open[st] = t, [t, t, set()]
        f = self.open.get(st)
        if f and new:
            f[1] = t
            f[2].add(topic)

    def on_output(self, t, st, pose):
        """pose: (x, y, z, qx, qy, qz, qw), or None for an empty detection array."""
        new = st not in self.out_seen
        self.out_seen.add(st)
        bad = pose is None or not all(map(math.isfinite, pose))
        moved = None if new or bad or self.pose is None else max(abs(a - b) for a, b in zip(pose, self.pose)) > 1e-6
        if not bad:
            self.pose = pose
        self.out.append((t, new, bad, math.nan if self.newest is None else self.newest - sec(st),
                         t - self.first[st] if new and st in self.first else None, moved))

    def close(self, now, grace=None):
        """Frames whose first input came >= grace s ago: record which inputs never arrived."""
        g = self.grace if grace is None else grace
        for st in [s for s, f in self.open.items() if now - f[0] >= g]:
            first, last, got = self.open.pop(st)
            self.frames.append((now, [x for x in self.inputs if x not in got], last - first))

    def period(self, topic):
        """Frame period: median step between consecutive new stamps over the whole run."""
        s = [sec(e[1]) for e in self.ev[topic] if e[3]]
        steps = [b - a for a, b in zip(s, s[1:]) if b > a]
        return q(steps, 0.5) if steps else None

    def stats(self, t0, t1):
        dt = max(t1 - t0, 1e-9)
        win = lambda xs: [x for x in xs if t0 < x[0] <= t1]
        s = {'topics': {}, 'restarts': sum(t0 < t <= t1 for t in self.restarts)}
        for tp in self.inputs:
            ev, per = win(self.ev[tp]), self.period(tp)
            new = [sec(e[1]) for e in ev if e[3]]
            miss = sum(max(0, round((b - a) / per) - 1) for a, b in zip(new, new[1:]) if b > a) if per else 0
            ts = [t0] + [e[0] for e in ev] + [t1]
            s['topics'][tp] = dict(rate=len(ev) / dt, new=len(new) / dt, repeat=len(ev) - len(new),
                                   miss=100 * miss / max(1, miss + len(new)), mbps=sum(e[2] for e in ev) / dt / 1e6,
                                   silence=max(b - a for a, b in zip(ts, ts[1:])))
        fr = win(self.frames)
        full = [f[2] for f in fr if not f[1]]
        s['frames'] = dict(n=len(fr), full=len(full), missing=Counter(m for f in fr for m in f[1]),
                           spread=(q(full, 0.5), max(full, default=math.nan)))
        bx = win(self.boxes)
        px, dep = [b[1] for b in bx if b[1]], [b[2] for b in bx if not math.isnan(b[2])]
        s['box'] = dict(n=len(bx), empty=100 * sum(b[1] == 0 for b in bx) / max(1, len(bx)),
                        px=(q(px, 0.5), min(px, default=0)), depth=(q(dep, 0.5), max(dep, default=math.nan)))
        o = win(self.out)
        new = [x for x in o if x[1]]
        d = [x[4] for x in new if x[4] is not None]
        lag = [x[3] for x in o if not math.isnan(x[3])]
        ref = sum(1 for e in win(self.ev['/camera_info']) if e[3])
        s['out'] = dict(n=len(o), rate=len(o) / dt, new=len(new) / dt, fresh=100 * len(new) / max(1, ref),
                        nopose=100 * sum(x[2] for x in o) / max(1, len(o)),
                        repeat=len(o) - len(new), moved=sum(1 for x in o if x[5]),
                        lag=(q(lag, 0.5), max(lag, default=math.nan)),
                        delay=(q(d, 0.5), q(d, 0.9), max(d, default=math.nan), len(d)))
        return s


def fmt(s):
    L = [f'  {"input":<20}{"msg/s":>7}{"new/s":>7}{"repeat":>7}{"miss%":>7}{"MB/s":>7}{"silence":>10}']
    for tp, v in s['topics'].items():
        L.append(f'  {tp:<20}{v["rate"]:7.1f}{v["new"]:7.1f}{v["repeat"]:7d}{v["miss"]:7.1f}{v["mbps"]:7.1f}'
                 f'{v["silence"] * 1e3:7.0f} ms')
    if s['restarts']:
        L.append(f'  sim time started over {s["restarts"]}x (Stop/Play): stamps before and after are not compared')
    f = s['frames']
    if f['n'] and len(s['topics']) > 1:
        miss = ', '.join(f'{k} {n}' for k, n in f['missing'].most_common())
        L.append(f'  frames {f["n"]}: all inputs {f["full"]} ({100 * f["full"] / f["n"]:.0f}%)'
                 + (f', missing {miss}' if miss else '')
                 + (f' | inputs of a frame arrive within med {f["spread"][0] * 1e3:.0f} '
                    f'max {f["spread"][1] * 1e3:.0f} ms' if f['full'] else ''))
    b = s['box']
    if b['n']:
        L.append(f'  box in mask: empty in {b["empty"]:.0f}% of {b["n"]} frames, median {b["px"][0]:.0f} px '
                 f'(min {b["px"][1]}) | box depth med {b["depth"][0]:.2f} max {b["depth"][1]:.2f} m')
    o = s['out']
    if not o['n']:
        return '\n'.join(L + [f'  {OUTPUT}: nothing received'])
    L.append(f'  {OUTPUT}: {o["rate"]:.1f} msg/s, {o["new"]:.2f} new stamps/s ({o["fresh"]:.0f}% of input '
             f'frames), no pose {o["nopose"]:.0f}%, repeated stamps {o["repeat"]} (pose changed in {o["moved"]})')
    L.append(f'    stamp lag behind newest input med {o["lag"][0]:.2f} max {o["lag"][1]:.2f} s sim | first input -> '
             f'output med {o["delay"][0] * 1e3:.0f} p90 {o["delay"][1] * 1e3:.0f} max {o["delay"][2] * 1e3:.0f} ms '
             f'(n={o["delay"][3]})')
    return '\n'.join(L)


def counters():
    """Kernel UDP/IP counters and NIC byte counters: host-wide (a --network host container sees the host's)."""
    c = {}
    try:
        with open('/proc/net/snmp') as fh:
            ls = fh.read().splitlines()
        for h, v in zip(ls[::2], ls[1::2]):
            c.update({f'{h.split(":")[0]}.{k}': int(x) for k, x in zip(h.split()[1:], v.split()[1:])})
        for n in os.listdir('/sys/class/net'):
            if n != 'lo' and not n.startswith(('docker', 'veth', 'br-', 'virbr')):
                for k in ('rx_bytes', 'tx_bytes', 'rx_dropped'):
                    v = read_int(f'/sys/class/net/{n}/statistics/{k}')
                    if v is not None:
                        c[f'{n}/{k}'] = v
    except OSError:
        pass
    return c


def net_line(c0, c1, dt):
    d, dt = {k: v - c0.get(k, 0) for k, v in c1.items()}, max(dt, 1e-9)
    nics = [k[:-9] for k in d if k.endswith('/rx_bytes')]
    s = ''
    if nics:
        n = max(nics, key=lambda n: d[n + '/rx_bytes'] + d.get(n + '/tx_bytes', 0))
        rx, tx, sp = d[n + '/rx_bytes'] / dt / 1e6, d.get(n + '/tx_bytes', 0) / dt / 1e6, read_int(f'/sys/class/net/{n}/speed')
        s = (f'{n}{" (Wi-Fi!)" if os.path.exists(f"/sys/class/net/{n}/wireless") else ""} rx {rx:.1f} tx {tx:.1f} MB/s'
             + (f' = {800 * max(rx, tx) / sp:.0f}% of {sp} Mb/s' if sp and sp > 0 else ', link speed unknown')
             + f', rx_dropped +{d.get(n + "/rx_dropped", 0)} | ')
    return s + 'kernel ' + ' '.join(f'{k.split(".")[1]} +{d[k]}' for k in KERNEL if k in d)


def header():
    prof = os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE')
    L = [f'bridge_probe  ROS_DOMAIN_ID={os.environ.get("ROS_DOMAIN_ID", "unset (0)")}  '
         f'RMW={os.environ.get("RMW_IMPLEMENTATION", "default")}  profile={prof or "none"}',
         'sysctl ' + ' '.join(f'{k.split("/")[1]}={read_int("/proc/sys/net/" + k)}' for k in SYSCTL)]
    try:
        with open(prof) as fh:
            if 'SHM' not in fh.read():
                L.append('note: the Fast DDS profile has no SHM transport, so every local subscriber gets its own UDP copy')
    except (OSError, TypeError):
        pass
    return '\n'.join(L)


def endpoints(node):
    from rclpy.qos import ReliabilityPolicy
    tag = lambda xs: ', '.join(
        f'{i.node_name}[{"R" if i.qos_profile.reliability == ReliabilityPolicy.RELIABLE else "BE"}]' for i in xs) or '-'
    L = []
    for t in INPUTS + (OUTPUT, '/tracking_visualization'):
        pubs = node.get_publishers_info_by_topic(t)
        subs = [i for i in node.get_subscriptions_info_by_topic(t) if i.node_name != node.get_name()]
        L.append(f'  {t:<24} pub {tag(pubs):<30} sub {tag(subs)}' + (f'   <-- {len(pubs)} publishers' if len(pubs) > 1 else ''))
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--period', type=float, default=5.0, help='seconds (wall) between reports')
    ap.add_argument('--no-images', action='store_true', help='inputs: /camera_info only (see above)')
    ap.add_argument('--grace', type=float, default=1.0, help='seconds to wait for the rest of a frame')
    a = ap.parse_args()

    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image
    from vision_msgs.msg import Detection3DArray

    p = Probe(INPUTS[3:] if a.no_images else INPUTS, a.grace)
    rclpy.init()
    node = rclpy.create_node('bridge_probe')
    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)  # matches any publisher, asks for no resends
    def on_input(raw, tp):  # raw bytes: the stamp is read in place, mask and depth only viewed as arrays
        t, st = time.monotonic(), cdr_stamp(raw)
        p.on_input(tp, t, st, len(raw))
        if tp in ('/depth', '/segmentation_mask'):
            try:
                p.on_image(tp, t, st, image_array(raw))
            except (struct.error, ValueError, UnicodeDecodeError):
                pass

    for tp in p.inputs:
        node.create_subscription(CameraInfo if tp == '/camera_info' else Image, tp,
                                 lambda raw, tp=tp: on_input(raw, tp), qos, raw=True)

    def on_output(m):
        r = m.detections[0].results if m.detections else None
        x = r[0].pose.pose if r else None
        p.on_output(time.monotonic(), (m.header.stamp.sec, m.header.stamp.nanosec), None if x is None else (
            x.position.x, x.position.y, x.position.z, x.orientation.x, x.orientation.y, x.orientation.z, x.orientation.w))
    node.create_subscription(Detection3DArray, OUTPUT, on_output, qos)

    print(header(), flush=True)
    t_start = time.monotonic()
    st = dict(t=t_start, c=counters(), eps=None)
    c_start = st['c']

    def tick():
        now, c = time.monotonic(), counters()
        p.close(now)
        eps = endpoints(node)
        if eps != st['eps']:
            print('endpoints ([R] reliable, [BE] best effort):\n' + eps)
            st['eps'] = eps
        print(f'--- {time.strftime("%H:%M:%S")} {now - t_start:5.0f} s | {net_line(st["c"], c, now - st["t"])}\n{fmt(p.stats(st["t"], now))}', flush=True)
        st.update(t=now, c=c)

    node.create_timer(a.period, tick)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        now = time.monotonic()
        p.close(now, grace=0)
        print(f'=== whole run, {now - t_start:.0f} s | {net_line(c_start, counters(), now - t_start)}\n'
              f'{fmt(p.stats(t_start, now))}', flush=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
