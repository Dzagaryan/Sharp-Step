import json,random
from pathlib import Path
root=Path(__file__).resolve().parent
d=json.loads((root.parent/"north-star-chroma-live-dev-v1/design.json").read_text())
d.update(arms=["R8x","C8x","CX8x"],post={"R8x":"RAW","C8x":"C","CX8x":"CX"},
    exposure_ms={k:8 for k in ("R8x","C8x","CX8x")},raw_arms=["R8x"],adaptive=[],
    camera_phase_s={k:-.006 for k in ("R8x","C8x","CX8x")},
    contrasts=[["C8x","CX8x"],["R8x","CX8x"],["R8x","C8x"]],
    implementation_sha="14e16896bbf847bf7963f11d2f28a36587e11382e032b7e8b13e203f196a9316")
blocks=[(n,b,k) for n,b in d["assignments"] for k in ("stop","go")]
rng=random.Random(9045126);rng.shuffle(blocks);order=[]
for n,b,k in blocks:
    arms=list(d["arms"]);rng.shuffle(arms);order.extend([n,b,a,k] for a in arms)
d["order"]=order
(root/"design.json").write_text(json.dumps(d,indent=2)+"\n")
