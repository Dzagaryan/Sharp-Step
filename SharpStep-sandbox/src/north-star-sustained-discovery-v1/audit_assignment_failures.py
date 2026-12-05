"""Describe assigned failures and bounded route EPE after the complete registered analysis."""
from pathlib import Path
import json
import re
import numpy as np

root = Path(__file__).resolve().parent
design = json.loads((root/"design.json").read_text())
if not all((root/"cases"/f"{clip}-{arm}"/"load-after.txt").exists() for clip,arm in design["order"]):
    raise SystemExit("Required 50 terminal assignments")
summary = json.loads((root/"summary.json").read_text())
result = {"arms":{}, "failed_cases":[], "quality_review":"All named limits refer to assigned-route means. For a missing arm EPE ranges from 0 to 2 px independently. Timing from an acquisition failure cannot be recovered unless the stream was saved."}
for arm in design["arms"]:
    endpoints=[]
    complete=0
    errors={}
    for clip in design["clips"]:
        key=clip["clip_id"]
        case=root/"cases"/f"{key}-{arm}"
        row=summary["cases"][f"{key}/{arm}"]
        if row["status"]=="scored":
            complete+=1
        if row["valid_primary"]:
            endpoints.append(row["quality"]["methods"]["output"]["endpoint_px192"])
            continue
        terminal_log=(case/"run.log").read_text(errors="replace").splitlines()
        exception=next((line for line in reversed(terminal_log) if re.match(r"^(RuntimeError|AssertionError|ValueError|OSError|Exception|PermissionError|MemoryError):",line)), None)
        errors[key]=row["reason"] or row["status"]
        result["failed_cases"].append({"route":key,"arm":arm,"status":row["status"],"reason":row["reason"],"last_native_exception_verbatim":exception,"saved_native_trajectory":(case/"physics/trajectory.npz").exists(),"saved_native_metadata":(case/"physics/metadata.json").exists(),"saved_motor_vectors":(case/"vision/all-actor-applications.npz").exists(),"original_log":str((case/"run.log").relative_to(root))})
    total=len(design["clips"])
    result["arms"][arm]={"complete_original_acquisitions":sum((root/"cases"/f"{s['clip_id']}-{arm}"/"failed-exit-code.txt").exists()==False for s in design["clips"]),"verified_recordings":complete,"assigned":total,"valid_epe":len(endpoints),"valid_epe_fraction":len(endpoints)/total,"mean_epe_IFF_all_valid":float(np.mean(endpoints)) if len(endpoints)==total else None,"possible_mean_epe_all_assigned":[sum(endpoints)/total,(sum(endpoints)+2*(total-len(endpoints)))/total],"invalid_routes":errors}
c,s = (result["arms"][arm]["possible_mean_epe_all_assigned"] for arm in design["arms"])
bound=[s[0]-c[1],s[1]-c[0]]
assert np.allclose(summary["primary"]["gain_bounds_px"],bound,rtol=0,atol=1e-10)
result["possible_mean_paired_gain_all_assigned"]=bound
(root/"assignment-accounting.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
