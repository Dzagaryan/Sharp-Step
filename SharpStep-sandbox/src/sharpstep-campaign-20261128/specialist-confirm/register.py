"""A new independent sequence using the established balanced Go2 motion distribution."""
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
prior = json.loads((here.parent / "compact-confirm/design.json").read_text())
profiles = ("straight", "accelerate_brake", "turn", "lateral", "changing_speed")
surfaces = ("flat", "wave", "uneven")
clips = []
for i in range(1800):
    seed = 94470001 + i
    rng = np.random.default_rng(seed)
    speed, slow = rng.uniform(.32, .49), rng.uniform(.18, .30)
    yaw = rng.choice([-1, 1]) * rng.uniform(.22, .5)
    shift = rng.uniform(1., 1.5)
    profile = profiles[i % len(profiles)]
    path = {
        "straight": [[-2, speed, 0, 0], [5, speed, 0, 0]],
        "accelerate_brake": [[-2, 0, 0, 0], [.4, 0, 0, 0], [1, speed, 0, 0],
                             [3.5, speed, 0, 0], [4.15, 0, 0, 0], [5, 0, 0, 0]],
        "turn": [[-2, speed, 0, 0], [shift, speed, 0, 0], [shift + .3, speed, 0, yaw],
                 [3.8, speed, 0, yaw], [4.15, speed, 0, 0], [5, speed, 0, 0]],
        "lateral": [[-2, slow, 0, 0], [shift, slow, 0, 0], [shift + .4, slow, np.sign(yaw) * .18, 0],
                    [3.7, slow, np.sign(yaw) * .18, 0], [4.15, slow, 0, 0], [5, slow, 0, 0]],
        "changing_speed": [[-2, slow, 0, 0], [shift, slow, 0, 0], [shift + .55, speed, 0, 0],
                           [3.3, speed, 0, 0], [4, slow, 0, 0], [5, slow, 0, 0]]
    }[profile]
    initial = {name: round(rng.uniform(-radius, radius), 5) for name, radius in (("x", .30), ("y", .30), ("yaw", .20))}
    clips.append(dict(clip_id=f"{i+1:04}", seed=seed, scene_seed=seed+1000000,
                      trajectory_group_id=f"specialist-native-{seed}", initial_pose=initial,
                      surface=surfaces[i % len(surfaces)], split="confirmation", profile=profile,
                      command_waypoints=np.round(path, 5).tolist()))
for left in range(0, len(clips), 15):
    assert len({(s["surface"], s["profile"]) for s in clips[left:left+15]}) == 15
assert not {c["seed"] for c in prior["clips"]} & {c["seed"] for c in clips}
prior.pop("looks")
prior["clips"] = clips
content = json.dumps(prior, indent=1, allow_nan=False) + "\n"
dest = here / "design.json"
if dest.exists() and dest.read_text() != content:
    raise RuntimeError("Different pre-existing cohort schedule")
dest.write_text(content)
