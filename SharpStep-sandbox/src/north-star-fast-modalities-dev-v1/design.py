from pathlib import Path
import json
import random
root=Path(__file__).resolve().parent
d=json.loads((root.parent/"north-star-acquisition-live-dev-v1/design.json").read_text())
d["arms"]=["Sx","Bx","BPx","FPx"]
d["camera_phase_s"]={a:-.006 for a in d["arms"]}
d["order"]=[[r,b,a,k] for r,b in d["assignments"] for a in d["arms"] for k in ("stop","go")]
random.Random(263419).shuffle(d["order"])
d["source_modes"]={"Sx":"S","Bx":"B","BPx":"B","FPx":"C"}
d["preview_arms"]=["BPx","FPx"]
assert len(d["order"])==16
(root/"design.json").write_text(json.dumps(d,indent=2)+"\n")
