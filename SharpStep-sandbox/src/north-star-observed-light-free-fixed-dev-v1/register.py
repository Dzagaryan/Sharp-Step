import json,random
from pathlib import Path
R=Path(__file__).resolve().parent
d=json.loads((R.parent/"north-star-observed-light-live-dev-v1/design.json").read_text())
arms=["F20_50","F8_5000"];d.update(arms=arms,no_observer=True,conditions={a:d["conditions"][a] for a in arms},camera_phase_s={a:-.006 for a in arms})
d["order"]=[[name,b,arm,kind] for name,b in d["assignments"] for arm in arms for kind in ("stop","go")]
random.Random(34988529).shuffle(d["order"])
(R/"design.json").write_text(json.dumps(d,indent=2)+"\n")
