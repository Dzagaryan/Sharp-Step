import json
from pathlib import Path
import random
ROOT=Path(__file__).resolve().parent;native=ROOT.parent/"north-star-visual-stop-mixture-v1"
d=json.loads((native/"design.json").read_text())
arms=["standardstop","mixturestop","standardgo","mixturego"]
serial=[(s["clip_id"],a) for s in d["clips"] for a in arms]
random.Random(19354277).shuffle(serial)
d.update(arms=arms,live_order=serial,order=serial,doses_ms={a:0 for a in arms},duration_s=3.48,frames=102,grace_ms=3.,capture="fixed8",restoration="original live Photon S with causal sensor-only geometry",native_source=native.name,
    assignment="paced transfer on known native phase and starting conditions",ideal_reference="previously closed native event-clock ideal for the same initial state")
(ROOT/"design.json").write_text(json.dumps(d,indent=2)+"\n")
