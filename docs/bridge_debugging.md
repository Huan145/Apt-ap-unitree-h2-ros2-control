# Bridge debugging: apt-ipc ⇄ apt2

Question: is the domain bridge the reason FoundationPose is unstable? Measure first (`tools/bridge_probe.py`),
then change one thing per run.

## The link as configured (repo state, Dec 3)

```
apt-ipc (RTX 3080, domain 99)                                      apt2 192.168.0.110 (2× RTX 4090, domain 0)
Isaac Sim ── /rgb /depth /camera_info ──┐                          container isaac_ros_fp (GPU 0, --network host)
semantic_mask_node ── /segmentation_mask ┴─► domain_bridge ──LAN──► Selector ─► estimation | tracking
visualizer, navigators ◄───────────────────── /tracking/output ◄─────────────────────────────┘
```

- `config/bridge_config.yaml`: the four inputs (+ `/active_target`) 99 → 0; `/tracking/output` and
  `/tracking_visualization` 0 → 99. No `qos:` keys, so domain_bridge's defaults apply: reliability and durability
  copied from the publisher, `keep_last`, depth 10.
- Its header says "Run on both machines"; the README says one instance. Two instances deliver every frame twice.
- Fast DDS, UDPv4 only, pinned to the wired IP (`fastdds_lan_only.xml`). `useBuiltinTransports=false` also turns
  shared memory off: every local subscriber of an image (mask node, visualizer, RViz, bridge, probe) gets its own
  UDP copy.
- sysctl (measured Dec 4, both machines): `rmem_*` and `wmem_*` 64 MB; `ipfrag_*` at the kernel defaults.
- Per frame (measured Dec 4): rgb 0.78 MB + depth 1.03 MB + mask 0.26 MB = **2.07 MB** (~259k px per image, e.g.
  720×360), 17.6 fps → 37.5 MB/s, 12 % of the **2.5 GbE** link (apt-ipc `enp6s0` → apt2 `eno1`). The Dec 3 estimate
  (1280×720, 7.37 MB, 1 GbE) was wrong.

## Suspects and what the probe shows for each

| # | suspect | probe signature |
|---|---|---|
| 1 | bridge running twice | `<-- 2 publishers` on an input (apt2) or on `/tracking/output` (apt-ipc); inputs `repeat` ≈ half the messages |
| 2 | link saturated | NIC line ≥ ~80 % of the link speed; `miss%` and incomplete frames on apt2; kernel counters climbing on apt2 |
| 3 | kernel drops (socket buffers, IP reassembly) | `RcvbufErrors`, `InErrors`, `ReasmFails`, `ReasmTimeout` climbing on apt2 while the NIC is not full |
| 4 | reliable images over the LAN | images tagged `[R]`; few drops, but a long or spiky `first input -> output` on apt-ipc |
| 5 | wrong interface | `(Wi-Fi!)`, or the MB/s on a NIC you did not expect |
| 6 | upstream, not the bridge | already on **apt-ipc**: `repeat`, `miss%` or incomplete frames (Isaac Sim, or the mask node falling behind) |
| 7 | FoundationPose, not the bridge | inputs clean on both sides, yet output stamps repeat for ~`reset_period`, `no pose` during estimations, slow outputs while GPU 0 is busy |

## Run

Copy the probe to apt2 once (the container sees `~/workspaces/isaac_ros-dev` as `/workspaces/isaac_ros-dev`):
`rsync -av tools/bridge_probe.py apt2@192.168.0.110:~/workspaces/isaac_ros-dev/`

```bash
# both machines: where does the bridge run? (on the host this also lists the container's processes)
pgrep -af domain_bridge

# apt-ipc
conda activate ik_env && source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=99
cd ~/Github/h2-ros2-control && python3 tools/bridge_probe.py | tee ~/probe_ipc.log

# apt2: docker exec -it isaac_ros_fp bash, then (domain 0)
source /opt/ros/jazzy/setup.bash
python3 /workspaces/isaac_ros-dev/bridge_probe.py --no-images | tee /workspaces/isaac_ros-dev/probe_apt2.log
# apt2 host, meanwhile: anything else on GPU 0?
nvidia-smi
```

Use `--no-images` on apt2 unless the bridge runs there: on the far side of the bridge each image subscriber pulls
its own copy across the LAN, so the probe would add as much load as it measures. The probe subscribes best effort,
reads the header stamp from the raw bytes and views only mask and depth as arrays (no ROS deserialization). Each
report starts with the wall-clock time, to line it up with the navigator log.

Two runs, probes started first, Ctrl-C at the end (prints the whole-run summary):
1. **Standing**, 60 s, box in view, tracking.
2. **Walking**: one `h2_local_navigator` approach, as on Dec 1.

## Read

- **apt-ipc inputs** are what Isaac Sim and the mask node produce. A clean source has `msg/s` = `new/s`,
  `repeat` 0, `miss%` 0 and `frames … all inputs` near 100 %. Anything else here is upstream of the bridge.
- **apt2 vs apt-ipc**: the same topic's `msg/s` and `miss%` on both sides is the loss across the bridge. With
  `--no-images` only `/camera_info` is compared; it is tiny and rarely lost, so for the images read the kernel
  counters and the NIC line on apt2.
- **`/tracking/output` on apt-ipc** covers the whole loop: `% of input frames` is how many frames come back with
  their own stamp, `first input -> output` is the loop delay measured on one clock (no clock sync needed), and
  `stamp lag` is how old (sim s) a pose is when it arrives.
- **Repeated output stamps**: `pose changed in` ≈ all of them means fresh poses carrying a stale stamp
  (FoundationPose's stamping, not the bridge, and `obs_by_arrival` is safe). ≈ 0 means the same result sent again:
  FoundationPose is not getting complete frames.
- **`box in mask`** (only with images, so apt-ipc): box pixels in `/segmentation_mask` and the box's median depth in
  `/depth`, same frame. While poses are missing: `empty` near 100 % = nothing to estimate from (box out of the
  image, wrong `/active_target`, label lost); box depth above FoundationPose's `max_depth`
  (`ros2 param get /foundationpose_node max_depth`) = box cut off; both fine = FoundationPose itself.

## Next: one change per run, probe again after each

1. **Exactly one bridge.** Prefer apt-ipc: then only the bridge process talks across the LAN, not Isaac Sim itself.
2. **Kernel drops** (suspect 3), on both machines:
   ```bash
   sudo sysctl -w net.core.rmem_max=67108864 net.core.rmem_default=67108864 \
                  net.core.wmem_max=67108864 net.core.wmem_default=67108864
   sudo sysctl -w net.ipv4.ipfrag_high_thresh=134217728 net.ipv4.ipfrag_time=3    # ROS 2 DDS tuning guide
   ```
   `-w` lasts until reboot (`/etc/sysctl.d/` for good). Restart the bridge, Isaac Sim and FoundationPose: socket
   buffers are sized when a socket opens.
3. **Less data** (suspect 2): 640×360 render product (4× less), or publish every 2nd frame.
4. **QoS** (suspect 4): `qos: {reliability: best_effort, depth: 1}` under each image topic in `bridge_config.yaml`.
   A lost fragment then drops that frame instead of holding up the ones behind it.
5. **FoundationPose** (suspect 7): relaunch with `reset_period:=10000`. If the stamp jumps follow (every ~10 s wall
   instead of ~5), the stale stamps come from the Selector, not the bridge.

## Results

**Dec 4, standing, box in view** (one bridge, on apt-ipc; apt2 probe with `--no-images`).
**Verdict: the bridge is not the cause.**

| | apt-ipc (domain 99) | apt2 (domain 0) |
|---|---|---|
| inputs | 17.6 fps each, repeat 0, miss 0 %, all four inputs in 100 % of frames, within 6 ms | `/camera_info` 17.6 fps, repeat 0, miss 0 % |
| network | `enp6s0` 2.5 GbE, 37.5 MB/s out (12 %) | `eno1` 2.5 GbE, 37.5 MB/s in (12 %) |
| kernel drops | 0 | 0 |
| `/tracking/output` | ~12 msg/s, ~0.5 new stamps/s (2–3 % of frames), no pose ~50 % | same |
| first input → output | med 648, p90 683, max 730 ms | med 648, p90 683, max 729 ms |

- Same delay on both sides: the trip through the bridge and back adds nothing measurable. The ~650 ms is spent on
  apt2, after the frame has arrived.
- The stale stamps and missing poses are already in FoundationPose's own output on apt2, before the bridge: the stamp
  changes only every ~2 s wall (~25 messages per stamp), and where there is a pose it usually differs from the
  previous one, i.e. fresh poses with an old stamp.
- `reset_period` was 2 s, which matches the stamp changing every ~2 s: every tracking message carries the stamp of
  the frame the last full estimate used, not of the frame it was computed from.
- This run did not show the real failure: no pose for hundreds of seconds during an approach. Next: an approach
  run with both probes (now with the `box in mask` line and the wall-clock time on each report) and the navigator log,
  kept running through the outage.
