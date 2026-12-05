import json,random
from pathlib import Path
here=Path(__file__).resolve().parent
d=json.loads((here.parent/"north-star-light-switch-live-v1/design.json").read_text())
arms=["F8","L","S","F"]
r=random.Random(1074063447)
blocks=[[[n,b,a,k] for a in arms] for n,b in d["assignments"] for k in ("stop","go")]
for v in blocks:r.shuffle(v)
r.shuffle(blocks)
d.update(arms=arms,conditions={k:dict(exposure=8 if k=="F8" else None,policy=k) for k in arms},controls_without_observer=["F8"],order=sum(blocks,[]),
  camera_phase_s={k:-.006 for k in arms},post="adaptive-Photon",calibration_source="north-star-light-switch-live-v1",
  conditional_threshold=1.9910740651307515,contrast=[["F8","L"],["L","S"],["L","F"],["S","F"]],paired_raw_arms=["F8","L"])
(here/"design.json").write_text(json.dumps(d,indent=2)+"\n")
