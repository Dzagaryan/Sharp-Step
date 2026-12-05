import itertools
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
template = json.loads((here.parent/"closed-loop-pointing/design.json").read_text())
base = {(s["surface"], s["profile"]):s for s in template["clips"]}
policies = ("learn_visual", "learn_gyro", "gyro_visual")
orders = list(itertools.permutations(policies))
cases, queue = [], []
for i in range(72):
    j = i%36
    source = base[("flat", "wave", "uneven")[j%3], ("A", "B")[(j//3)%2]]
    seed = 97284001+i
    rng = np.random.default_rng(seed)
    shift = i>=36
    camera_response = (rng.uniform(.82, 1.12)*rng.uniform(.91, 1.09, size=3)).tolist() if shift else [1., 1., 1.]
    ident = f"predict-{i+1:03d}"
    cases.append(dict(source, clip_id=ident, trajectory_group_id=ident, split="transfer" if shift else "nominal",
                      seed=seed, scene_seed=seed+1000000, camera_response=camera_response,
                      initial_pose={k:float(rng.uniform(-a, a)) for k, a in
                                    (("x", .10 if shift else .07), ("y", .10 if shift else .07), ("yaw", .24 if shift else .12))}))
    queue.extend((ident, arm) for arm in orders[(j%6+j//6+i//36)%6])
template.update(clips=cases, arms=policies)
for name, content in (("design.json", json.dumps(template, indent=1)+"\n"),
                      ("order.tsv", "".join(f"{key}\t{arm}\n" for key,arm in queue))):
    p = here/name
    assert not p.exists() or p.read_text()==content
    p.write_text(content)
