"""Register three independent native Go2 starts for each terrain and gait profile."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
template = json.loads((HERE.parent / "rgb-confirm/design.json").read_text())
templates = {c["profile"]: c["command_waypoints"] for c in template["clips"]}
profiles = ("straight", "accelerate_brake", "turn", "lateral", "changing_speed")
surfaces = ("flat", "wave", "uneven")
clips = []
for index in range(45):
    seed = 90142001 + index
    rng = np.random.default_rng(seed)
    profile = profiles[index % 5]
    speed, slow = rng.uniform(.32, .49), rng.uniform(.18, .30)
    sign = rng.choice([-1, 1])
    yaw = sign * rng.uniform(.22, .50)
    shift = rng.uniform(1, 1.5)
    waypoints = np.array(templates[profile], dtype=float)
    positive = np.unique(waypoints[:, 1][waypoints[:, 1] > 0])
    if len(positive) and profile in ("lateral", "changing_speed"):
        slow_mask = waypoints[:, 1] == positive[0]
    else:
        slow_mask = np.zeros(len(waypoints), dtype=bool)
    fast_mask = (waypoints[:, 1] > 0) & ~slow_mask
    waypoints[slow_mask, 1] = slow
    waypoints[fast_mask, 1] = speed
    if profile in ("turn", "lateral", "changing_speed"):
        waypoints[1:3, 0] += shift - waypoints[1, 0]
    waypoints[waypoints[:, 2] != 0, 2] = sign * .18
    waypoints[waypoints[:, 3] != 0, 3] = yaw
    pose = {k: round(rng.uniform(-a, a), 5) for k, a in (("x", .30), ("y", .30), ("yaw", .20))}
    clips.append(dict(clip_id=f"{index+1:02}", seed=seed, scene_seed=seed+1000000,
                      trajectory_group_id=f"confirm-area-rgb-{seed}", initial_pose=pose,
                      surface=surfaces[index % 3], split="confirmation", profile=profile,
                      command_waypoints=np.round(waypoints, 5).tolist()))
design = dict(template, clips=clips)
assert all(sum(c["profile"] == p and c["surface"] == s for c in clips) == 3 for p in profiles for s in surfaces)
dest = HERE / "design.json"
encoded = json.dumps(design, indent=2, allow_nan=False) + "\n"
if dest.exists() and dest.read_text() != encoded:
    raise RuntimeError("Stored registration differs from reconstruction")
dest.write_text(encoded)
