from pathlib import Path
import json
import random
root=Path(__file__).resolve().parent
d=json.loads((root.parent/"north-star-early-phase-live-v1/design.json").read_text())
d["arms"]=["Sm6","Pm6","Sm6x","Pm6x"]
d["camera_phase_s"]={k:-.006 for k in d["arms"]}
d["order"]=[[*pair,arm,kind] for pair in d["assignments"] for arm in d["arms"] for kind in ("stop","go")]
random.Random(260917).shuffle(d["order"])
assert len(d["order"])==16 and len(d["assignments"])==2
(root/"design.json").write_text(json.dumps(d,indent=2)+"\n")
