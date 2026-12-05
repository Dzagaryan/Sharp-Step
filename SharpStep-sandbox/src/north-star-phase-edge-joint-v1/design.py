"""Freeze the pixel-only detector comparison within the shifted exposure schedule."""
from pathlib import Path
import random
import json
root=Path(__file__).resolve().parent
d=json.loads((root.parent/"north-star-phase-live-v1/design.json").read_text())
arms=["S6","E6"]
order=[[*case,a,k] for case in d["assignments"] for a in arms for k in ("stop","go")]
random.Random(21391443).shuffle(order)
d.update(arms=arms,order=order,camera_phase_s={a:.006 for a in arms},calibration_source="north-star-edge-confirm-v1")
(root/"design.json").write_text(json.dumps(d,indent=2)+"\n")
