import json
from pathlib import Path
import random
HERE=Path(__file__).resolve().parent
d=json.loads((HERE.parent/"north-star-visual-stop-mixture-live-v1/design.json").read_text())
arms=["auditstop","eagerstop","auditgo","eagergo"]
order=[(s["clip_id"],a) for s in d["clips"] for a in arms]
random.Random(19380929).shuffle(order)
d.update(arms=arms,order=order,live_order=order,doses_ms={a:0 for a in arms},
    intervention="same unoptimized MixtureDetector, same sensor-only S and GS8. Serialize audit once on P10 before or after publication.",
    native_source="north-star-visual-stop-mixture-v1")
(HERE/"design.json").write_text(json.dumps(d,indent=2)+"\n")
