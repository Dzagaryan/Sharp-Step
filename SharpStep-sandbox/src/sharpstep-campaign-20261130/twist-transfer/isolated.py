from pathlib import Path
import json
import os
import sys
import time
import numpy as np
import torch
root=Path(sys.argv[1]);sys.path.insert(0,str(root))
from go2_forecast import Predictor,sample_history
torch.set_num_threads(1);os.sched_setaffinity(0,{16});model=Predictor()
errors=[];cost=[];names=["imu","joints","feet","last_targets","current_twist"];ages=[]
jobs=json.loads((root/"jobs.json").read_text())
for job in jobs:
    cut=job["cut"];p=job["p"]
    with np.load(root/f"inputs-{job['index']}.npz") as a:
        feed={k:{field:a[k+"_"+field] for field in ("measured_s","received_s","values")} for k in names}
        begin=time.perf_counter_ns()
        x,last=sample_history(cut,feed);neutral=model.predict(x,cut);now=time.perf_counter_ns()
        y=model.predict(x,cut,p);end=time.perf_counter_ns()
        for v in feed.values():
            v["values"][v["received_s"]>cut+1e-9]=np.nan
        x2,_=sample_history(cut,feed)
        np.testing.assert_array_equal(x,x2);np.testing.assert_array_equal(neutral,model.predict(x2,cut,{**p,"received_s":cut+.001}))
        for probability in (0.,.1,.25,.5,.75,.9,1.):
            weighted=model.predict(x,cut,p,execution_probability=probability)
            np.testing.assert_allclose(weighted,neutral+probability*(a["result"]-neutral),atol=1e-5,rtol=0.)
        for invalid in (-.001,1.001,np.nan):
            try:
                model.predict(x,cut,p,execution_probability=invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid execution confidence accepted")
        err=[float(np.max(np.abs(x-a["x"]))),float(np.max(np.abs(neutral-a["neutral"]))),float(np.max(np.abs(y-a["result"])))]
        assert err[0]==0 and max(err[1:])<1e-5,(job["key"],err)
        errors.append(err);cost.append([(now-begin)/1e6,(end-now)/1e6]);ages.append([max(last[k]) for k in names])
res=dict(traces=len(jobs),keys=[j["key"] for j in jobs],max_errors=np.max(errors,0).tolist(),timing_columns=["sample_and_neutral_ms","additional_plan_pass_ms"],
    timing_p50_p95=np.quantile(cost[1:],[.5,.95],axis=0).tolist(),max_age_s=dict(zip(names,np.max(ages,0).tolist())),future_corruption_and_late_packet_identical=True,execution_confidence_scenarios_verified=7)
(root/"out.json").write_text(json.dumps(res))
