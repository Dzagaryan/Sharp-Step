from pathlib import Path
import importlib.util
import json
import sys
import time
import numpy as np
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('forecast_error_metrics',HERE.parent/"twist-transfer/uncertainty.py")
ev=importlib.util.module_from_spec(s);s.loader.exec_module(ev)
def main():
    while len(list((HERE/"runs").glob("*/*.json")))<216:
        time.sleep(2)
    d=HERE.parent/"twist-transfer";spec=json.loads((d/"design.json").read_text())
    fams=[q["family"] for q in spec["families"]];rows=[json.loads(p.read_text()) for p in (HERE/"runs").glob("*/*.json")]
    with np.load(d/"predictions.npz") as a:
        truth=a["truth"];reference=a["conditioned"];ref0=a["state"][:,0]
    rng=np.random.default_rng(600174);idx=rng.integers(len(fams),size=(12000,len(fams)))
    def summary(v):
        return dict(mean=v.mean(0).tolist(),ci=np.quantile(v[idx].mean(1),[.025,.975],axis=0).tolist())
    out={}
    for mode in ("early","late"):
        for branch,axis in (("base",0),("mixed",7),("cancel",8)):
            rr=sorted([r for r in rows if r["branch"]==branch and r["scenario"]==mode],key=lambda z:z["family"])
            assert [r["family"] for r in rr]==fams
            y=np.stack([r["output"]["y"] for r in rr]);neutral=np.stack([r["inputs"]["state"] for r in rr])
            if mode=="late":
                assert np.max(abs(y-neutral))<1e-7 and not any(r["inputs"]["plan"] for r in rr)
            e=ev.metrics(y,truth[:,axis])[0];e0=ev.metrics(neutral,truth[:,axis])[0]
            ideal=reference[:,axis] if mode=="early" else ref0
            error_ideal=ev.metrics(ideal,truth[:,axis])[0]
            costs=np.stack([[(v["inputs"]["started"]-v["output"]["epoch"])*1e-6,
                (v["output"]["wrote"]-v["inputs"]["started"])*1e-6,
                (v["output"]["arrived"]-v["output"]["epoch"])*1e-6] for v in rr])
            out[f"{mode}/{branch}"]=dict(issued=len(rr),on_time=int((costs[:,2]<=20).sum()),verified_plan_used=sum(v["inputs"]["plan"] for v in rr),
                timing_p50_p95=np.percentile(costs,[50,95],axis=0).tolist(),max_total_ms=float(costs[:,2].max()),
                observed=summary(e),same_inputs_without_plan=summary(e0),plan_gain=summary(e0-e),ideal_sensor_delivery=summary(error_ideal),
                difference_to_ideal=summary(e-error_ideal),last_age_ms_p95={k:float(np.quantile([v["inputs"]["last_age_ms"][k] for v in rr],.95)) for k in rr[0]["inputs"]["last_age_ms"]})
    all_times=[(r["output"]["arrived"]-r["output"]["epoch"])*1e-6 for r in rows]
    dest=dict(trials=len(rows),families=len(fams),messages=sum(r["events"] for r in rows),on_time=sum(t<=20 for t in all_times),
        p50_p95_p99=np.percentile(all_times,[50,95,99]).tolist(),time_columns=["decision_wakeup_ms","sample_and_infer_ms","full_receipt_from_cutoff_ms"],
        error_columns=["translation_mm","rotation_deg","ray_1m_px192"],horizons_ms=[20,55,100,160],outcomes=out)
    (HERE/"results.json").write_text(json.dumps(dest,indent=1,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
