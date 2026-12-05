from pathlib import Path
import json
import random
root=Path(__file__).resolve().parent
d=json.loads((root.parent/"north-star-acquisition-confirm-v1/design.json").read_text())
ids=sorted(c["clip_id"] for c in d["clips"])[:2]
d["assignments"]=[r for r in d["assignments"] if r[0] in ids]
d["clips"]=[c for c in d["clips"] if c["clip_id"] in ids]
d["arms"]=["Sx","F2x","F8x","R2x","R8x"]
d["exposure_ms"]={"Sx":None,"F2x":2,"F8x":8,"R2x":2,"R8x":8}
d["raw_arms"]=["R2x","R8x"]
d["camera_phase_s"]={a:-.006 for a in d["arms"]}
d["order"]=[[r,b,a,k] for r,b in d["assignments"] for a in d["arms"] for k in ("stop","go")]
random.Random(78419031).shuffle(d["order"])
d["calibration"]=[r for r in d["calibration"] if r[0] in ids]
d["calibration_source"]="north-star-acquisition-confirm-v1"
d.pop("timing_blocks")
assert len(d["order"])==20 and len(d["calibration"])==24
(root/"design.json").write_text(json.dumps(d,indent=2)+"\n")
