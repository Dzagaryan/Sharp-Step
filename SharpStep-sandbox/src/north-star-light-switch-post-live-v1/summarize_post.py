"""Summarize complete independent paths, matched optical prefixes, motor deadlines and physical clocks."""
import argparse,importlib.util,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/"north-star-light-switch-live-v1"
s=importlib.util.spec_from_file_location("previous_grouping",ROOT.parent/"north-star-observed-light-live-dev-v1/summarize.py")
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=1,allow_nan=False)+"\n")
def share(values):
    x=np.asarray(values,dtype="f8");mean=float(x.mean());err=3.182446305284263*np.std(x,ddof=1)/2 if len(x)==4 else None
    return dict(n=len(x),mean=mean,ci95=[mean-err,mean+err] if err is not None else None)
def ag(xs):
    v=old.groups(xs)
    v["multiple_slot_frames"]=sum(x["pace"]["extra_packets_in_shared_slot"] for x in xs)
    v["missing"]=sum(len(x["pace"]["unconsumed_ids"]) for x in xs)
    v["geometry_valid"]=sum(x["geometry"]["valid"] for x in xs)
    # Evaluate the raw/processed image on the same actual optical and motor trajectory.
    q=[x["video"]["quality_by_frame"] for x in xs]
    ws=[w for x in xs for w in x["video"]["windows"] if not w["tail"] and w["eligible"]]
    den=sum(w["eligible"] for w in ws)
    v["same_input_post_gain"]={k:float(np.mean([a-b for row in q for a,b in zip(row["available"][k],row["raw"][k],strict=True)])) for k in ("full_db","crop_db")}
    v["same_input_post_gain"].update(epe=sum(w["eligible"]*(w["scores"]["raw"]["epe"]-w["scores"]["available"]["epe"]) for w in ws)/den if den else None,
        retention=sum(w["eligible"]*(w["scores"]["available"]["retention"]-w["scores"]["raw"]["retention"]) for w in ws)/den if den else None)
    return v
def pair(xs,ys):
    by={};age=[];ownage=[];full=[];crop=[];epe=[]
    for x,y in zip(xs,ys,strict=True):
        n=x["route"];v=old.pair(x,y);ref=ag([x]);test=ag([y]);v["route_age_gain"]=ref["common_p95"]-test["common_p95"]
        v["route_own_gain"]=ref["own_ack_p95"]-test["own_ack_p95"]
        by[n]=v;age.append(v["route_age_gain"]);ownage.append(v["route_own_gain"])
        full.append(v["common_psnr_gain_db"]["full_db"]);crop.append(v["common_psnr_gain_db"]["crop_db"])
        if v["common_epe_gain"] is not None:epe.append(v["common_epe_gain"])
    a=ag(xs);b=ag(ys);den=sum(v["endpoints"] for v in by.values())
    return dict(states=by,actual_full_db=b["quality"]["full_db"]-a["quality"]["full_db"],actual_crop_db=b["quality"]["crop_db"]-a["quality"]["crop_db"],
      pooled_common_p95_gain=a["common_p95"]-b["common_p95"],pooled_own_p95_gain=a["own_ack_p95"]-b["own_ack_p95"],
      common_3d_endpoints=den,matched_epe_gain=sum(v["endpoints"]*v["common_epe_gain"] for v in by.values() if v["endpoints"])/den if den else None,
      state_balanced_common_p95=share(age),state_balanced_own_p95=share(ownage),state_balanced_full=share(full),state_balanced_crop=share(crop),
      state_balanced_epe=share(epe),earlier=sum(v["earlier"] for v in by.values()),same=sum(v["same"] for v in by.values()),later=sum(v["later"] for v in by.values()))
def main(scores,out):
    d=read(ROOT/"design.json");pairs={};groups={};detail={};proof={};optical={}
    optics=ROOT.parent/"north-star-variable-light-command-optics-v1/scores"
    new={};oldraw={}
    for n,b,a,k in d["order"]:
        row=read(scores/("-".join([n,b,a,k])+".json"))
        new[n,a,k]=row
        if a in d["paired_raw_arms"]:oldraw[n,a,k]=read(PREVIOUS/"scores"/("-".join([n,b,a,k])+".json"))
        detail["/".join((n,a,k))]={i:row[i] for i in ("switch","programmed_ms","first_red","stop","timely","false_frames","extra_cm","last_safe","omit_extra_cm","pace","exact_twin","geometry","source_misses","program_fallback")}
        rr=row["motion_audit"]
        if rr:
            proof["/".join((n,a,k))]=dict(decisions=len(rr),actual_bit_true=sum(v["actual"]>=1.9910740651307515 for v in rr),
                source_after_lock_changes=sum(v["native_only_would_read_more"]>0 for v in rr),bit_changes=sum(v["changed_bit"] for v in rr),
                min_host_ms=min(v["min_host_ms"] for v in rr),min_native_ms=min(v["min_native_ms"] for v in rr))
    for kind in ("stop","go"):
        names=[n for n,b in d["assignments"]]
        for arm in d["arms"]:groups[kind+"/"+arm]=ag([new[n,arm,kind] for n in names])
        for a,b in d["contrast"]:pairs["/".join((kind,a,b))]=pair([new[n,a,kind] for n in names],[new[n,b,kind] for n in names])
        for arm in d["paired_raw_arms"]:
            pairs["/".join((kind,arm+"_RAW",arm))]=pair([oldraw[n,arm,kind] for n in names],[new[n,arm,kind] for n in names])
    for (n,arm,k),r in new.items():
        if arm=="F8":continue
        baseline=oldraw[n,"F8",k];trace=old.pair(baseline,r)
        branch=dict(d["assignments"])[n]
        nominal=read(optics/("-".join((n,branch,"F8",k))+".json"))
        choices=nominal["schedules"][arm]
        count=trace["common_frames"]
        optical["/".join((n,arm,k))]=dict(common_frames=count,common_pose_schedule_diffs=[i for i in range(count) if choices[i]!=r["programmed_ms"][i]],
            all_schedule_diffs=[i for i in range(102) if choices[i]!=r["programmed_ms"][i]],fork_native_s=trace["fork_native_s"])
    vals=list(new.values())
    counts=dict(streams=len(vals),frames=102*len(vals),actual_actors=sum(x["actor_count"] for x in vals),optical=sum(x["subsamples"] for x in vals),
        ack=sum(sum(v is not None for v in x["common_age_ms"]) for x in vals),pace=sum(x["pace"]["eligible"] for x in vals),
        timely_stop=sum(x["timely"] for x in vals),false_go=sum(bool(x["false_frames"]) for x in vals if x["kind"]=="go"),
        twins=sum(x["exact_twin"] for x in vals),programming_fallback=sum(len(x["program_fallback"]) for x in vals))
    save(out/"results.json",dict(counts=counts,groups=groups,contrasts=pairs,motion=proof,optical_replay=optical,routes=detail))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--scores",type=Path,default=ROOT/"scores");ap.add_argument("--out",type=Path,default=ROOT);a=ap.parse_args();main(a.scores,a.out)
