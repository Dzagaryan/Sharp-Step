"""Independently reproduce the preregistered t statistic and check all acquired endpoint inputs."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import numpy as np
from scipy.stats import ttest_1samp

root = Path(__file__).resolve().parent
design = json.loads((root / "design.json").read_text())
if any(not (root / "cases" / f"{key}-{arm}" / "load-after.txt").is_file() for key,arm in design["order"]):
    raise SystemExit("Acquisition remains open")
subprocess.run(["sha256sum", "--quiet", "-c", "registration.sha256"], cwd=root, check=True)
summary = json.loads((root / "summary.json").read_text())
primary = summary["primary"]
arms = design["arms"]
route_gains = []
timing = {a: [] for a in arms}
audit = {}
for spec in design["clips"]:
    route = spec["clip_id"]
    rows = [summary["cases"][f"{route}/{arm}"] for arm in arms]
    if all(r["valid_primary"] for r in rows):
        candidate, reference = [r["quality"]["methods"]["output"] for r in rows]
        gains = [part["sum_endpoint_error"] / part["eligible"] for part in (candidate, reference)]
        route_gains.append(gains[1]-gains[0])
    for arm,row in zip(arms,rows):
        if row["status"] != "scored":
            timing[arm].extend([float("inf")]*900)
            continue
        original = json.loads((root/"cases"/f"{route}-{arm}"/"vision/wall-clock.json").read_text())
        values = [r["scheduled_center_to_use_ms"] if r["host_used_s"] is not None else float("inf") for r in original["frames"]]
        assert len(values) == 900
        timing[arm].extend(values)
        assert row["n_applied"] == row["physics"]["applied_frame_sha_verified"]
        assert len(row["quality"]["windows"]) == 30
        assert row["quality"]["methods"]["output"]["scored_frames"] == 360
for arm,ages in timing.items():
    row=summary["arms"][arm]
    p95=np.quantile(ages,.95,method="inverted_cdf")
    assert (not np.isfinite(p95) and row['all_assigned_p95_ms_unverified_as_infinite'] is None) or abs(p95-row['all_assigned_p95_ms_unverified_as_infinite'])<1e-7
    assert sum(a<=1000/30+1.e-8 for a in ages)==row['within_period']
    audit[arm] = {"design_assigned_centers":len(ages),"in_budget":row['within_period'],"verified_against_original_clock":True}
if len(route_gains)==25:
    result=ttest_1samp(route_gains,popmean=0.,alternative='greater')
    ci=result.confidence_interval(confidence_level=.95)
    assert abs(float(ci.low)-primary['one_sided_lower95_px'])<1.e-10
    assert bool(result.pvalue<.05)==primary['primary_confirmed']
    test={"n":25,"df":24,"mean_gain_px":float(np.mean(route_gains)),"t":float(result.statistic),
          "p_one_sided":float(result.pvalue),"one_sided_lower95_px":float(ci.low)}
else:
    assert not primary['primary_confirmed']
    test={"n_valid":len(route_gains),"p_one_sided":None,"reason":"Registered primary requires all 25 valid route pairs."}
report={'primary':test,'age_crosscheck':audit,'result_statuses':dict(Counter(row['status'] for row in summary['cases'].values()))}
(root/'independent-result-audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(report,indent=2))
