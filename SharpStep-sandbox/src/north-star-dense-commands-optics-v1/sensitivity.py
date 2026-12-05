import json
from pathlib import Path
from summary import mean,route_ci
ROOT=Path(__file__).resolve().parent
d=json.loads((ROOT/"results.json").read_text());out={}
for name,exclusions in (("all_AB",set()),("other_AB",{"dense-01-A"}),("states_02_03",{"dense-01-A","dense-01-B","dense-01-Z"})):
    by_case={b:r for b,r in d["by_branch"].items() if (name=="states_02_03" or not b.endswith("-Z")) and b not in exclusions}
    effect={}
    for m in ("epe","retention","full_db","crop_db"):
        effects=[]
        for state in d["states"]:
            pairs=[v for b,v in by_case.items() if b.startswith(state+"-")]
            if not pairs:continue
            sign=-1 if m=="epe" else 1
            effects.append(mean([sign*(v["P/sensor_post"][m]-v["S/sensor_post"][m]) for v in pairs]))
        effect[m]=route_ci(effects)
    out[name]=dict(cases=list(by_case),eligible_windows=sum(d["coverage"][b]["supported"] for b in by_case),
                   windows=len(by_case)*12,points=sum(d["coverage"][b]["points"] for b in by_case),gain_P_vs_S=effect)
(ROOT/"contact-sensitivity.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
