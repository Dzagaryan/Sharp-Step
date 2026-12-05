"""After observing the fall, omit the entire affected initial condition as a secondary check."""
import json
from frontier import ROOT, BUDGET, signals, calculation

all_cases=signals()["dense"]
cases=[r for r in all_cases if r[0]!="dense-01"]
turns=[r for r in cases if r[1]!="Z"]
assert len(cases)==864 and len(turns)==576
out={label:{str(b):calculation(rows,b,False) for b in BUDGET} for label,rows in (("all",cases),("turns",turns))}
(ROOT/"whole-state-sensitivity.json").write_text(json.dumps(out,indent=2)+"\n")
