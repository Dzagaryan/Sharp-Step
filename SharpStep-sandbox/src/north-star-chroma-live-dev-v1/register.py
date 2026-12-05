import json,random
from pathlib import Path
root=Path(__file__).resolve().parent
d=json.loads((root.parent/"north-star-fast-fixed-dev-v1/design.json").read_text())
post=dict(R8x="RAW",W8x="W",C8x="C",F8x="FIELD",SCx="C",PCx="C")
d.update(arms=list(post),post=post,exposure_ms={k:None if k in ("SCx","PCx") else 8 for k in post},
    raw_arms=["R8x"],camera_phase_s={k:-.006 for k in post},adaptive=["SCx","PCx"],
    contrasts=[["R8x","C8x"],["W8x","C8x"],["F8x","C8x"],["SCx","PCx"],["C8x","SCx"],["R8x","W8x"]],
    quality_windows=list(range(0,96,12))+[90],
    operator_sha="b42e87d54f250c2af265b38380b1845976605267254a174095705da271e6ce70",
    gate=dict(min_rtf=.98,min_fps=29.4,max_terminal_debt_ms=20,max_p95_native_debt_ms=10,max_p95_period_ms=45,min_acks=102))
d["order"]=[[route,b,arm,k] for route,b in d["assignments"] for arm in post for k in ("stop","go")]
random.Random(53088017).shuffle(d["order"])
(root/"design.json").write_text(json.dumps(d,indent=2)+"\n")
