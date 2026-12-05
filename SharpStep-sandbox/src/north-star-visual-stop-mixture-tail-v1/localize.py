"""Reconcile all 2×1020 scheduled frame receipts and every earlier control opportunity."""
from pathlib import Path
import csv
import json
import math
from statistics import median
import numpy as np

ROOT=Path(__file__).resolve().parent;LIVE=ROOT.parent/"north-star-visual-stop-mixture-live-v1"
THRESHOLD=1000/30.
read=lambda p:json.loads(p.read_text())
def delta(later,earlier):return 1000*(later-earlier)

def sequence(case):
    c=read(case/"controller.json");cam=read(case/"vision/camera.json");wall=read(case/"wall-clock.json")
    poll={round(r["native_s"]*50):r["host_monotonic_s"] for r in c["rows"]}
    grace={round(t*50):a for t,a in cam["grace_calls"]}
    with np.load(case/"actual-actions.npz") as z:host=z["applied_host_monotonic_s"];native=z["applied_s"];actor=z["raw_actor_12"]
    with np.load(case/"wall-clock.npz") as z:nclock=z["native_time_s"];hclock=z["observed_host_monotonic_s"]
    data=[]
    for r,w in zip(cam["frames"],wall["frames"]):
        i=r["frame_id"];center=w["center_observed_host"];j=round(r["ack_native_s"]*50)
        exact=float(np.interp(r["center_s"],nclock,hclock));assert abs(center-exact)<1e-8
        assert abs(r["ack_wall_s"]-host[j])<1e-8 and abs(native[j]-r["ack_native_s"])<1e-8
        l,r0,h,g,p,a=[r[k] for k in ("linear_ready_wall_monotonic_s","raw_ready_wall_monotonic_s","enhanced_ready_wall_monotonic_s","decision_wall_monotonic_s","poll_wall_s","ack_wall_s")]
        ages={k:delta(x,y) for k,x,y in (("center_to_linear",l,center),("linear_to_raw",r0,l),("raw_to_enhanced",h,r0),("enhanced_to_decision",g,h),("decision_to_poll",p,g),("poll_to_motor",a,p))}
        assert all(v>=0 for v in ages.values()) and abs(sum(ages.values())-w["observed_center_to_ack_ms"])<1e-5
        age=sum(ages.values());na=1000*(native[j]-r["center_s"]);prior=poll[j-1];previous_write=host[j-1]
        opportunity=("enhanced_not_yet_available" if h>prior else "decision_ready_before_prior_poll_return" if g<=prior else "prior_poll_return_inside_detector")
        previous_met=delta(previous_write,center)<=THRESHOLD
        prev_poll_to_enhanced=delta(h,prior);prev_poll_to_decision=delta(g,prior)
        grace_now=grace.get(j,0.);grace_before=grace.get(j-1,0.)
        data.append(dict(case=case.name,method="mixture" if "mixture" in case.name else "standard",seed=case.name[:6],stimulus="stop" if case.name.endswith("stop") else "go",frame=i,
            raw_sha=r["raw_sha"],enhanced_sha=r["enhanced_sha"],late=bool(age>THRESHOLD),age_host=age,age_native=na,
            late_excess=age-THRESHOLD,scheduled_age=delta(a,w["center_scheduled_host"]),
            wall_minus_native=age-na,late_if_no_wall_slip=na>THRESHOLD,
            prior_poll_to_enhanced=prev_poll_to_enhanced,prior_poll_to_decision=prev_poll_to_decision,
            decision_to_first_delivered=delta(r["first_delivered_wall_s"],g),first_delivered_to_poll=delta(p,r["first_delivered_wall_s"]),
            prior_poll_to_first_delivered=delta(r["first_delivered_wall_s"],prior),
            prior_poll_to_linear=delta(l,prior),prior_poll_to_raw=delta(r0,prior),prior_poll_wall_age=delta(prior,center),prior_motor_age=delta(previous_write,center),
            earlier_motor_would_be_timely=bool(previous_met),previous_tick_opportunity=opportunity,prior_control_grid=native[j-1],current_control_grid=native[j],
            grace_current=grace_now,grace_previous=grace_before,
            could_eliminate_lateness_merely_by_subtracting_full_detector_duration=bool(ages["enhanced_to_decision"]>=age-THRESHOLD),
            decision_to_poll_ms=ages["decision_to_poll"],
            nominal_center_slip=delta(center,w["center_scheduled_host"]),control_period_between_actual_writes_ms=delta(a,previous_write),
            simultaneous_batch=sum(abs(q["ack_wall_s"]-a)<1e-9 for q in cam["frames"] if q["ack_wall_s"] is not None),**ages))
    return data
if __name__=="__main__":
    streams={q.parent.name:sequence(q.parent) for q in sorted((LIVE/"cases").glob("*/finished.txt"))}
    allrows=[x for v in streams.values() for x in v];late=[]
    for x in allrows:
        if not x["late"]:continue
        other="mixture" if x["method"]=="standard" else "standard"
        o=streams[x["seed"]+"-"+other+x["stimulus"]][x["frame"]]
        late.append(dict(**x,other_age_host=o["age_host"],other_late=o["late"],other_equal_rgb=(x["raw_sha"]==o["raw_sha"] and x["enhanced_sha"]==o["enhanced_sha"]),
             other_detector_ms=o["enhanced_to_decision"],other_center_to_linear=o["center_to_linear"],other_photons_ms=o["linear_to_raw"],
             other_restore_ms=o["raw_to_enhanced"],other_decision_to_poll=o["decision_to_poll"],other_poll_to_motor=o["poll_to_motor"],
             other_age_native=o["age_native"],other_wall_minus_native=o["wall_minus_native"]))
    stages=("center_to_linear","linear_to_raw","raw_to_enhanced","enhanced_to_decision","decision_to_poll","poll_to_motor")
    summary={}
    for key,nlate in (("standard",3),("mixture",11)):
        l=[v for v in late if v["method"]==key];all_data=[v for v in allrows if v["method"]==key]
        assert len(l)==nlate and len(all_data)==1020
        # Which stage had not yet returned at the previous real poll (an optimistic timestamp for admission).
        def earliest_unfinished(x):
            if x["prior_poll_to_linear"]>0:return "radiance"
            if x["prior_poll_to_raw"]>0:return "photon_conversion"
            if x["prior_poll_to_enhanced"]>0:return "S_restoration"
            if x["prior_poll_to_decision"]>0:return "detector"
            return "already_decoded"
        for v in l:v["previous_poll_earliest_unfinished"]=earliest_unfinished(v)
        summary[key]=dict(total=len(all_data),late=len(l),paired_exact_pixels=sum(x["other_equal_rgb"] for x in l),paired_also_late=sum(x["other_late"] for x in l),
             late_without_wall_slip=sum(x["late_if_no_wall_slip"] for x in l),
             could_suffice_same_tick_upper_bound=sum(x["could_eliminate_lateness_merely_by_subtracting_full_detector_duration"] for x in l),
             prior_motor_timely=sum(x["earlier_motor_would_be_timely"] for x in l),
             prior_tick_diagnosis={k:sum(v["previous_poll_earliest_unfinished"]==k for v in l) for k in ("radiance","photon_conversion","S_restoration","detector","already_decoded")},
             summary_ms={k:dict(all_median=median(x[k] for x in all_data),late_median=median(x[k] for x in l),late_min=min(x[k] for x in l),late_max=max(x[k] for x in l)) for k in (*stages,"decision_to_first_delivered","first_delivered_to_poll","prior_poll_to_first_delivered","control_period_between_actual_writes_ms","late_excess","wall_minus_native")},
             actual_decoder_p95_ms=float(np.quantile([x["enhanced_to_decision"] for x in all_data],.95,method="inverted_cdf")))
    result=dict(summary=summary,late=late,period_ms=THRESHOLD)
    (ROOT/"localization.json").write_text(json.dumps(result,indent=2,default=lambda v:v.item(),allow_nan=False)+"\n")
    with (ROOT/"late-frames.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(late[0].keys()));w.writeheader();w.writerows(late)
    print([(k,v["prior_tick_diagnosis"],v["could_suffice_same_tick_upper_bound"]) for k,v in summary.items()])
