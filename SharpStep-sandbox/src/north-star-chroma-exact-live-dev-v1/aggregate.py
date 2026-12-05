"""Summarize all paired video frames, stateful RGB decisions, pace and physical packet freshness."""
import numpy as np

def mean(nums):return float(np.mean(nums)) if nums else None

def metric(windows,view,metric):
    selected=[w for w in windows if w["eligible"]]
    count=sum(w["eligible"] for w in selected)
    return sum(w["eligible"]*w["scores"][view][metric] for w in selected)/count if count else None

def arm(rows):
    wins=[w for r in rows for w in r["video"]["windows"] if not w["tail"]]
    tails=[w for r in rows for w in r["video"]["windows"] if w["tail"]]
    q={}
    for v in ("raw","available"):
        q[v]={k:mean([x for r in rows for x in r["video"]["quality_by_frame"][v][k]]) for k in ("full_db","crop_db")}
        q[v].update({k:metric(wins,v,k) for k in ("epe","retention")})
    regs=[r["pace"] for r in rows]
    obs=np.array([x if x is not None else np.inf for v in regs for x in v["observed_age_ms"]])
    obs95=float(np.percentile(obs,95,method="inverted_cdf"))
    return dict(quality=q,windows=len(wins),supported_windows=sum(w["eligible"]>0 for w in wins),endpoint_observations=sum(w["eligible"] for w in wins),
        eligible_tail=sum(w["eligible"] for w in tails),gray_equal=sum(r["gray_equal"] for r in rows),
        decision_changes_to_own_raw=sum(s["raw"]["decision"]!=s["delivered"]["decision"] for r in rows for s in r["detector"]),
        observed_age_p95_ms=obs95 if np.isfinite(obs95) else None,pace_pass=sum(z["eligible"] for z in regs),
        gates=[z["checks"] for z in regs],multi_polls=sum(z["multipacket_polls"] for z in regs),
        extra_shared_slot=sum(z["extra_packets_in_shared_slot"] for z in regs),
        missing=sum(len(z["unconsumed_ids"]) for z in regs),fps=[min(v["fps"] for v in regs),max(v["fps"] for v in regs)],
        overrides=sum(len(r["plan_override"]) for r in rows))

def contrast(rows,universe,ref,test,kind):
    diff=[];matched_points=0;matching_windows=0;decision_mismatch=0;common=0
    forks=[]
    for route,branch in universe:
        u=rows[route,branch,ref,kind];v=rows[route,branch,test,kind]
        fork=None
        if (u["stop"] or v["stop"]) and (u["stop"] or {}).get("tick")!=(v["stop"] or {}).get("tick"):
            fork=min(m["tick"]*.02 for m in [u["stop"],v["stop"]] if m)
        shared=[i for i in range(102) if fork is None or (i+.5)/30-.006+max(u["programmed_ms"][i],v["programmed_ms"][i])/2000<fork-1e-9]
        common+=len(shared)
        if fork is not None:forks.append([route,fork])
        decision_mismatch+=sum(u["detector"][i]["delivered"]["decision"]!=v["detector"][i]["delivered"]["decision"] for i in shared)
        qw=list(zip(u["video"]["windows"],v["video"]["windows"],strict=True))
        for a,b in qw:
            if a["tail"] or a["first"]+11 not in shared:continue
            assert a["reference_sha"]==b["reference_sha"] and a["eligible"]==b["eligible"]
            if a["eligible"]:
                delta=a["scores"]["available"]["epe"]-b["scores"]["available"]["epe"]
                diff.append((delta,a["eligible"]))
            matched_points+=a["eligible"];matching_windows+=1
    return dict(shared_decision_frames=common,different_decisions=decision_mismatch,physical_input_forks=forks,
                shared_windows=matching_windows,shared_endpoints=matched_points,
                shared_gain_epe=sum(d*n for d,n in diff)/matched_points if matched_points else None)
