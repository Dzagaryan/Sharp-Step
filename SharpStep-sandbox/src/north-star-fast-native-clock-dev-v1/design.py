import json
import random
from pathlib import Path
root=Path(__file__).resolve().parent
old=json.loads((root.parent/"north-star-acquisition-confirm-v1/design.json").read_text())
branch=dict(old["assignments"])
ordered=sorted(old["clips"],key=lambda c:c["clip_id"])
a=next(c for c in ordered if c["speed"]==.34 and branch[c["clip_id"]]=="left")
b=next(c for c in ordered if c["speed"]==max(x["speed"] for x in ordered if branch[x["clip_id"]]=="right") and branch[c["clip_id"]]=="right")
routes=[a,b];arms=["Sx","Px","F2x","R2x"]
d=dict(rates=[1000,500,200],routes=[s["clip_id"] for s in routes],arms=arms,
       gate=dict(min_rtf=.98,min_fps=29.4,max_terminal_debt_ms=20,max_p95_native_debt_ms=10,max_p95_period_ms=45,min_acks=102),
       qualifications={},rate_dirs={})
for hz in d["rates"]:
    folder=root/str(hz);folder.mkdir(exist_ok=True)
    v=dict(old,clips=routes,sample_hz=hz,arms=arms,assignments=[[s["clip_id"],branch[s["clip_id"]]] for s in routes],
           camera_phase_s={arm:-.006 for arm in arms},exposure_ms={"Sx":None,"Px":None,"F2x":2,"R2x":2},raw_arms=["R2x"])
    v.pop("timing_blocks")
    v["order"]=[[s["clip_id"],branch[s["clip_id"]],arm,k] for s in routes for arm in arms for k in ("stop","go")]
    random.Random(830091+hz).shuffle(v["order"])
    v["calibration"]=[[s["clip_id"],branch[s["clip_id"]],dose] for s in routes for dose in v["calibration_doses_ms"]]
    random.Random(114822+hz).shuffle(v["calibration"])
    d["qualifications"][str(hz)]=[[a["clip_id"],branch[a["clip_id"]],arm,"stop"] for arm in ("Sx","Px","R2x")]
    d["rate_dirs"][str(hz)]=str(hz)
    (folder/"design.json").write_text(json.dumps(v,indent=2)+"\n")
(root/"experiment.json").write_text(json.dumps(d,indent=2)+"\n")
