"""Only the assigned clock. Count ordinary 30 Hz observations between the single actuator deadline and the special ROI readout."""
from pathlib import Path
import json
import numpy as np
H=Path(__file__).resolve().parent;D=H/'confirmation'
data=json.loads((D/'design.json').read_text());centers=(np.arange(150)+.5)/30
rows={}
for s in data['clips'][::3]:
    b=s['packet']['apply_sim_s'];t=b-.020;goal=b+.035
    dist=np.abs(centers-goal);source=centers[centers+.012<=t+1e-9][-1]
    n=lambda tt:int(sum((centers+.012>t+1e-9)&(centers+.012<=tt+1e-9)))
    rows[s['family']]=dict(target_to_nearest_regular_center_ms=float(dist.min()*1000),source_age_at_decision_ms=float((t-source)*1000),
         new_regular_frames_available_by_onset=n(b),new_regular_frames_available_by_plus20=n(b+.020),new_regular_frames_available_by_roi_center=n(goal))
report=dict(families=len(rows),designated_center_exact_ordinary_30Hz=int(sum(z['target_to_nearest_regular_center_ms']<=1.e-6 for z in rows.values())),
  nearest_native_grid_ms_range=[float(min(z['target_to_nearest_regular_center_ms'] for z in rows.values())),float(max(z['target_to_nearest_regular_center_ms'] for z in rows.values()))],
  counts_at_least_one_additional={k:sum(z[k]>0 for z in rows.values()) for k in ('new_regular_frames_available_by_onset','new_regular_frames_available_by_plus20','new_regular_frames_available_by_roi_center')},families_detail=rows)
(D/'clock-design.json').write_text(json.dumps(report,indent=1)+'\n')
print({k:v for k,v in report.items() if k!='families_detail'})
