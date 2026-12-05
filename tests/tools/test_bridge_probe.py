"""bridge_probe on synthetic arrivals (no ROS): 1280x720 frames at 12 fps wall, 60 Hz sim stamps (RTF 0.2)."""
import random
import struct
import sys
import types
from types import SimpleNamespace as NS

import numpy as np

import bridge_probe as bp
from bridge_probe import INPUTS, Probe, cdr_stamp, image_array

FPS, SIM = 12.0, 1 / 60


def stamp(i):
    ns = round(i * SIM * 1e9)
    return ns // 10**9, ns % 10**9


def cdr_img(st, a, frame_id='Camera'):
    """Little-endian CDR of a sensor_msgs/Image holding array a (mono8 or 32FC1)."""
    b = bytearray(b'\x00\x01\x00\x00') + struct.pack('<iI', *st)
    pad = lambda: b.extend(bytes(-(len(b) - 4) % 4))
    s = lambda x: struct.pack('<I', len(x) + 1) + x.encode() + b'\0'
    b += s(frame_id); pad()
    b += struct.pack('<II', *a.shape) + s('32FC1' if a.dtype == np.float32 else 'mono8') + b'\0'; pad()
    b += struct.pack('<II', a.shape[1] * a.itemsize, a.nbytes) + a.tobytes()
    return bytes(b)


def box_frame(i, px, depth=2.0):
    """Mask with px box pixels and a depth image with the box at `depth` m, 36 x 72 like a small camera."""
    m, d = np.zeros((36, 72), np.uint8), np.full((36, 72), 9.0, np.float32)
    m.flat[:px], d.flat[:px] = 255, depth
    return cdr_img(stamp(i), m), cdr_img(stamp(i), d)


def run(n=240, drop=None, copies=None, delay=0.15, hold=1, seed=0):
    """drop[topic]: loss fraction; copies[topic]: deliveries per frame (2 = bridge running twice).
    FoundationPose answers every complete frame after `delay` s, stamped with the first frame of its
    `hold`-frame window (hold > 1 imitates a stamp that only moves at each re-estimation)."""
    rng, p, pending = random.Random(seed), Probe(INPUTS), []
    drop, copies = drop or {}, copies or {}
    for i in range(n):
        t, got = (i + 1) / FPS, set()
        for k, tp in enumerate(INPUTS):
            if rng.random() >= drop.get(tp, 0):
                got.add(tp)
                for c in range(copies.get(tp, 1)):
                    p.on_input(tp, t + 0.002 * k + 0.001 * c, stamp(i), 1000)
        if got == set(INPUTS):
            pending.append((t + delay, stamp(i - i % hold), (0.5 + 0.001 * i, 0, 0, 0, 0, 0, 1)))
        while pending and pending[0][0] <= t:
            p.on_output(*pending.pop(0))
    end = (n + 1) / FPS
    p.close(end, grace=0)
    return p.stats(0, end)


def test_cdr_stamp_both_endians():
    for enc, f in ((b'\x00\x01\x00\x00', '<iI'), (b'\x00\x00\x00\x00', '>iI')):
        assert cdr_stamp(enc + struct.pack(f, 12, 345) + bytes(8)) == (12, 345)


def test_clean_link():
    s = run()
    for v in s['topics'].values():
        assert v['repeat'] == 0 and v['miss'] == 0 and round(v['rate'] * 241 / FPS) == 240
    assert s['frames']['full'] == s['frames']['n'] == 240
    o = s['out']
    assert o['repeat'] == 0 and o['nopose'] == 0 and o['fresh'] > 95
    assert abs(o['delay'][0] - 0.15) < 0.01 and abs(o['lag'][0] - 2 * SIM) < SIM / 2   # 0.15 s wall = 2 frames


def test_depth_loss_and_second_bridge():
    s = run(drop={'/depth': 0.25}, copies={'/rgb': 2})
    assert 18 < s['topics']['/depth']['miss'] < 32
    assert s['topics']['/rgb']['repeat'] == 240 and s['topics']['/rgb']['miss'] == 0
    f = s['frames']
    assert f['missing'] == {'/depth': f['n'] - f['full']} and 0.68 < f['full'] / f['n'] < 0.82


def test_frozen_output_stamp_with_moving_pose():
    o = run(hold=78)['out']           # ~1.3 s sim between stamp jumps, as in the Dec 1 navigator logs
    assert o['fresh'] < 3 and o['repeat'] > 200 and o['moved'] == o['repeat']
    assert 1.25 < o['lag'][1] < 1.35


def test_stop_play_is_not_a_repeat():
    p = Probe(INPUTS[3:])
    for i in range(200):
        p.on_input('/camera_info', i / FPS, stamp(i % 100), 400)     # sim time starts over at frame 100
    s = p.stats(0, 200 / FPS)
    assert s['restarts'] == 1 and s['topics']['/camera_info']['repeat'] == 0


def test_image_array_reads_mask_and_depth():
    for frame_id in ('', 'C', 'head_yaw_link/Camera'):            # every alignment of what follows
        a = np.arange(36 * 72, dtype=np.float32).reshape(36, 72)
        assert np.array_equal(image_array(cdr_img((1, 2), a, frame_id)), a)
        assert np.array_equal(image_array(cdr_img((1, 2), (a % 256).astype(np.uint8), frame_id)), a % 256)


def test_box_pixels_and_depth():
    p = Probe(INPUTS)
    for i, px in enumerate((400, 0, 300, 500)):                    # frame 1: box out of the mask
        mask, depth = box_frame(i, px, depth=2.0 + i)
        p.on_image('/depth', i, stamp(i), image_array(depth))      # either order
        p.on_image('/segmentation_mask', i, stamp(i), image_array(mask))
    b = p.stats(-1, 10)['box']
    assert b['n'] == 4 and b['empty'] == 25 and b['px'] == (400, 300) and b['depth'] == (4.0, 5.0)


def test_net_line_reads_this_host():
    assert 'kernel' in bp.net_line(bp.counters(), bp.counters(), 1.0)


def test_main_wiring(monkeypatch, capsys):
    """main() against a fake rclpy: raw inputs, outputs, two reports, then Ctrl-C."""
    subs, timers = {}, []
    info = lambda name, rel: NS(node_name=name, qos_profile=NS(reliability=rel))

    class Node:
        def create_subscription(self, typ, topic, cb, qos, raw=False):
            subs[topic] = cb

        def create_timer(self, period, cb):
            timers.append(cb)

        def get_name(self):
            return 'bridge_probe'

        def get_publishers_info_by_topic(self, t):
            return [info('domain_bridge', 'R')] * (2 if t == '/rgb' else 1)

        def get_subscriptions_info_by_topic(self, t):
            return [info('bridge_probe', 'BE'), info('selector_node', 'BE')]

        def destroy_node(self):
            pass

    def spin(node):
        for i in range(30):
            mask, depth = box_frame(i, 0 if i < 3 else 600, depth=1.5)
            subs['/segmentation_mask'](mask)
            subs['/depth'](depth)
            for tp in ('/rgb', '/camera_info'):
                subs[tp](b'\x00\x01\x00\x00' + struct.pack('<iI', *stamp(i)) + bytes(100))
            pose = NS(position=NS(x=0.5, y=0.0, z=0.0), orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0))
            subs['/tracking/output'](NS(header=NS(stamp=NS(sec=stamp(i)[0], nanosec=stamp(i)[1])),
                                        detections=[NS(results=[NS(pose=NS(pose=pose))])] if i % 5 else []))
            if i in (14, 29):
                timers[0]()
        raise KeyboardInterrupt

    mods = {'rclpy': NS(init=lambda: None, create_node=lambda name: Node(), spin=spin, try_shutdown=lambda: None),
            'rclpy.executors': NS(ExternalShutdownException=type('ExternalShutdownException', (Exception,), {})),
            'rclpy.qos': NS(QoSProfile=lambda **kw: kw, ReliabilityPolicy=NS(RELIABLE='R', BEST_EFFORT='BE')),
            'sensor_msgs': NS(), 'sensor_msgs.msg': NS(CameraInfo=object, Image=object),
            'vision_msgs': NS(), 'vision_msgs.msg': NS(Detection3DArray=object)}
    for name, m in mods.items():
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        vars(sys.modules[name]).update(vars(m))
    monkeypatch.setattr(sys, 'argv', ['bridge_probe.py'])
    bp.main()
    out = capsys.readouterr().out
    assert 'pub domain_bridge[R], domain_bridge[R]' in out and '<-- 2 publishers' in out
    assert 'sub selector_node[BE]' in out and 'sub bridge_probe' not in out
    assert out.count('--- ') == 2 and '=== whole run' in out and 'frames 30: all inputs 30 (100%)' in out
    assert 'no pose 20%' in out
    assert 'box in mask: empty in 10% of 30 frames, median 600 px (min 600) | box depth med 1.50' in out
