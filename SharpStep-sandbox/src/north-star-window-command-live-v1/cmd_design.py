from pathlib import Path
import json,random
R=Path(__file__).resolve().parent
d=json.loads((R.parent/"north-star-window-live-v1/design.json").read_text())
arms=["S","P","B","BP","AP","FP"]
order=[(s["clip_id"],b,a,"stop") for s in d["clips"] for b in d["branches"] for a in arms]
order+=[("window-02","straight",a,"go") for a in arms]
random.Random(8906637).shuffle(order)
d.update(arms=arms,order=order,calibration_source="north-star-window-live-v1",calibration=[])
(R/"design.json").write_text(json.dumps(d,indent=2)+"\n")
