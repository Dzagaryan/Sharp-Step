"""Generate 12 independently sampled route/initial-condition assignments, once."""

from pathlib import Path
import json
import random
from itertools import permutations

ROOT = Path(__file__).resolve().parent
old = json.loads((ROOT.parent / "north-star-preview-forks-v1/design.json").read_text())
rng = random.Random(319742681)
orderings = list(permutations(("positive", "negative", "hold"))) * 2
rng.shuffle(orderings)
template = old["clips"][0]
clips = []
order = []
for i, arms in enumerate(orderings, 1):
    cid = f"confirm-{i:02}"
    spec = dict(
        template,
        clip_id=cid,
        trajectory_group_id=cid,
        split="prospective-12",
        seed=rng.randrange(94100000, 95100000),
        scene_seed=rng.randrange(95500000, 96500000),
        initial_pose={
            key: rng.uniform(-radius, radius)
            for key, radius in (("x", 0.040), ("y", 0.028), ("yaw", 0.080))
        },
    )
    clips.append(spec)
    order.extend([[cid, arm] for arm in arms])
assert len({v["seed"] for v in clips}) == len({v["scene_seed"] for v in clips}) == 12
old.update(
    format="sharpstep-prospective-gs8-preview-mechanism-1",
    clips=clips,
    order=order,
    scope="Independent prospective flat-scene confirmation of one specific fixed-GS8, frame-36 pre-exposure prediction. Three siblings per route; no latency comparison.",
)
old["preview"]["actual_shutters"] = {
    "default_ms": 8,
    "first_post_onset_turn_ms": 8,
    "first_post_onset_hold_ms": 8,
}
old["preview"]["applicability"] = (
    "Primary: one real 8ms exposure at center 36.5/30 on each of the 36 physical histories; no visual restoration gain inferred."
)
(ROOT / "design.json").write_text(json.dumps(old, indent=2) + "\n")
