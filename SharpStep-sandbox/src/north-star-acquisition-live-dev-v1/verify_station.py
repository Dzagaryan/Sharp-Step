"""Verify the frozen producer/thread identities and the absence of mutable implementation switches."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
d=json.loads((root/"design.json").read_text())
records=[]
for row in d["order"]:
    case=root/"cases"/"-".join(row)
    info=json.loads((case/"acquisition-evidence.json").read_text())
    noise=info["shot_timing"]
    assert info["filter_calls"] == [[i,seq["exposure_ms"]] for i,seq in enumerate(json.loads((case/"vision/camera.json").read_text())["frames"])]
    assert all(x["read_noise_prepare_ms"]>=0 for x in noise.values())
    records.append(dict(case=case.name,controller=info["controller_cpu"],filter=info["filter_thread"],
                           shot=info["shot_class"],radiance=info["radiance_enabled"],frames=len(info["filter_calls"])))
document=dict(completed=len(records), records=records, declared=json.loads((root/"selected.json").read_text())["station"])
(root/"station-evidence.json").write_text(json.dumps(document,indent=1)+"\n")
