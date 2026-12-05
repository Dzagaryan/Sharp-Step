"""Descriptive simulated aperture-close clock, measured relative to common frame centers."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
reg=json.loads((root/"registration.json").read_text())
records=[json.loads((root/f"clip-{k}.json").read_text()) for k in reg["clip_ids"]]
out={"scope":"Computed exactly from applied exposure arguments at common planned centers. Excludes transport, inference, wall time and controller policy ticks.",
     "by_light":{}}
for light in reg["light_electrons_at_8ms"]:
    windows=[w for row in records for w in row["windows_by_light"] if w["light"]==light]
    values={p:np.array([ms/2 for w in windows for ms in w["shutters_ms"][p][2:]]) for p in ("fixed","sensors","sensors_body")}
    out["by_light"][light]={"ready_after_center_ms":{p:{"mean":float(x.mean()),"p95":float(np.quantile(x,.95))} for p,x in values.items()},
                           "pre_command_advance_mean_ms":float((values["sensors"]-values["sensors_body"]).mean()),
                           "pre_command_advance_p95_statistic_ms":float(np.percentile(values["sensors"],95)-np.percentile(values["sensors_body"],95))}
(root/"readiness.json").write_text(json.dumps(out,indent=2)+"\n")
