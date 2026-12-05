"""Cross-check independently derived common supports and all route-level optical deltas."""
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
a=json.loads((HERE/"routes.json").read_text())
main=json.loads((HERE.parent/"results.json").read_text())
assert len(a["rows"])==48
for row in a["rows"]:
    key=f"{row['cue']}/{row['comparator']}/F8"
    ref=main["contrasts"][key]["states"][row["state"]]
    assert row["common_endpoints"]==ref["endpoints"] and row["common_frames"]==ref["common_frames"]
    assert row["changed_physical_action"]==(ref["fork_native_s"] is not None)
    for name,other in (("track_gain_px192",ref["common_epe_gain"]),("retention_gain",ref["retention_gain"]),
                       ("full_db",ref["common_psnr_gain_db"]["full_db"]),("crop_db",ref["common_psnr_gain_db"]["crop_db"])):
        assert (row[name] is None and other is None) or math.isclose(row[name],other,abs_tol=1e-10)
print("48 independent route/signal comparisons agree in benefit, common support, fork and retention")
