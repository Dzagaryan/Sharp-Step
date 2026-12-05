"""Assign camera phase and optical treatment on four existing physical maneuvers."""
from pathlib import Path
import json
import random

root=Path(__file__).resolve().parent
base=json.loads((root.parent/"north-star-edge-confirm-v1/design.json").read_text())
ids={"edge-confirm-01","edge-confirm-02","edge-confirm-04","edge-confirm-05"}
clips=[s for s in base["clips"] if s["clip_id"] in ids]
assign=[row for row in base["assignments"] if row[0] in ids]
arms=["S0","P0","S6","P6"]
order=[[*row,a,kind] for row in assign for a in arms for kind in ("stop","go")]
random.Random(160373995).shuffle(order)
design=dict(base,clips=clips,assignments=assign,arms=arms,order=order,calibration=[],calibration_source="north-star-edge-confirm-v1",
    camera_phase_s={a:(.006 if a.endswith("6") else 0.) for a in arms},development_anchor=None)
(root/"design.json").write_text(json.dumps(design,indent=2)+"\n")
