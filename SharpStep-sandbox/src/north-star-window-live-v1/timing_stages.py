"""Describe actual per-frame clocks on the 54 balanced STOP streams."""
from collections import defaultdict, Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())

def stats(v):
    v = sorted(v)
    return {"p50": v[(len(v)-1)//2], "p95": v[(95*len(v)+99)//100-1]}

buckets = defaultdict(lambda: defaultdict(list))
ticks = defaultdict(dict)
design = read(ROOT / "design.json")
for row in design["order"]:
    route, turn, arm, stimulus = row
    if stimulus != "stop":
        continue
    path = ROOT / "cases" / "-".join(row)
    frames = read(path / "vision/camera.json")["frames"]
    wall = read(path / "wall-clock.json")
    for frame in frames:
        i = frame["frame_id"]
        keys = ["linear_ready_wall_monotonic_s", "raw_ready_wall_monotonic_s",
                "enhanced_ready_wall_monotonic_s", "publish_before_wall_s", "poll_wall_s", "ack_wall_s"]
        stages = ["center_to_linear", "linear_to_raw", "raw_to_enhanced", "enhanced_to_publish",
                  "publish_to_poll", "poll_to_actor"]
        stamps = [wall["epoch_monotonic_s"] + frame["center_s"]] + [frame[k] for k in keys]
        assert all(t is not None for t in stamps) and stamps == sorted(stamps)
        for name, start, end in zip(stages, stamps[:-1], stamps[1:], strict=True):
            buckets[arm][name].append(1000*(end-start))
        ticks[arm][route,turn,i] = round(frame["ack_native_s"]*50)
summary = {}
for a, s in buckets.items():
    count = Counter(ticks[a][k]-ticks["S"][k] for k in ticks[a])
    summary[a] = dict(measured_intervals_ms={k: stats(v) for k,v in s.items()},
                      difference_in_20ms_motor_ticks_relative_to_S=dict(sorted(count.items())))
records = dict(frames_per_arm=918, basis="Same physical seed, turn and scheduled frame ID. Marginal stage quantiles are not additive.", arms=summary)
(ROOT/"timing-stages.json").write_text(json.dumps(records,indent=2)+"\n")
