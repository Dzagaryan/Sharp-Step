"""Фиксированная оценка всех фаз. Доступ к результатам только после полного N."""
import importlib.util
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta,nct,t

R=Path(__file__).resolve().parent
basefile=R.parent/"north-star-mixed-material-native-dev-v1/summary.py"
spec=importlib.util.spec_from_file_location("frozen_semantic_checks",basefile)
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.R=R


def effects(vals):
    x=np.asarray(vals,dtype=float);n=len(x)
    if not n:
        return dict(n=0,mean=None,sd=None,interval95=None)
    m=float(x.mean());sd=float(x.std(ddof=1)) if n>1 else None
    hw=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=m,sd=sd,interval95=[m-hw,m+hw] if n>1 else None,
                earlier=int((x>1e-7).sum()),unchanged=int((abs(x)<=1e-7).sum()),later=int((x< -1.e-7).sum()))


def cp_upper(k,n):
    return float(beta.ppf(.95,k+1,n-k)) if k<n else 1.


def plan_power(sd):
    n=20;df=n-1;q=t.ppf(.975,df)
    def power(g):
        nc=g*np.sqrt(n)/sd
        return nct.cdf(-q,df,nc)+1.-nct.cdf(q,df,nc)
    return dict(assumed_sd_ms=sd,halfwidth_ms=float(q*sd/np.sqrt(n)),mde80_ms=float(brentq(lambda g:power(g)-.8,0,sd)))


def labels(case,clock):
    latency=case[clock]
    success=case["status"]=="correct" and latency is not None and -1e-8<=latency<=300+1e-8
    return (float(np.clip(latency,0,300)) if success else 300.,bool(success))


def summarize():
    assert (R/"station-released-utc.txt").is_file(),"Закрытая выборка ещё выполняется"
    d=base.read(R/"design.json");jobs=d["assignments"]
    assert len(jobs)==80 and all((R/"cases"/"-".join(row)/"finished.txt").is_file() for row in jobs)
    assert len(list((R/"cases-scores").glob("*.json")))==80
    cv2.setNumThreads(1)
    cases=[base.one(row) for row in jobs]
    ix={(r["route"],r["color"],r["arm"]):r for r in cases}
    pairs=[];neutral=[]
    for design in d["clips"]:
        rid,sign=design["clip_id"],design["assigned_color"]
        arms=[ix[rid,sign,k] for k in ("P0","M0")]
        sham=[ix[rid,"none",k] for k in ("P0","M0")]
        pair=base.compare(*arms)
        exp=[]
        for arm,c in zip(("P0","M0"),arms,strict=True):
            with np.load(R/"cases"/f"{rid}-{sign}-{arm}"/"vision/frames.npz") as z:
                exp.append(np.sum(z["subframe_s"]>=c["physical_cue_s"]-1e-12,axis=1))
        np.testing.assert_array_equal(*exp)
        phase=round(arms[0]["physical_cue_s"]*200)%20
        assert phase==design["phase_tick"] and all(abs(c["physical_cue_s"]-design["cue_s"])<1e-10 for c in arms+sham)
        mix=np.flatnonzero((exp[0]>0)&(exp[0]<24))
        assert len(mix)<=1
        primary=[labels(a,"native_latency_ms") for a in arms];host=[labels(a,"host_latency_ms") for a in arms]
        pair.update(phase_tick=phase,phase_ms=5*phase,physical_onset_s=arms[0]["physical_cue_s"],
                    mixed_frame=int(mix[0]) if len(mix) else None,mixed_subsamples=int(exp[0][mix[0]]) if len(mix) else None,
                    first_fully_new_frame=int(np.flatnonzero(exp[0]==24)[0]),
                    correct_by_300ms=[a[1] for a in primary],primary_capped_ms=[a[0] for a in primary],
                    primary_gain_ms=primary[0][0]-primary[1][0],host_capped_gain_ms=host[0][0]-host[1][0])
        pairs.append(pair)
        q=base.compare(*sham)
        q.update(phase_tick=phase,fa=[a["status"]=="false_positive" for a in sham])
        neutral.append(q)
    pairs.sort(key=lambda a:a["phase_tick"]);neutral.sort(key=lambda a:a["phase_tick"])
    assert [p["phase_tick"] for p in pairs]==list(range(20))
    primary=effects([p["primary_gain_ms"] for p in pairs])
    host=effects([p["host_capped_gain_ms"] for p in pairs])
    sub=lambda where:effects([p["primary_gain_ms"] for p in pairs if where(p)])
    groups={}
    for j,name in enumerate(("P0","M0")):
        rows=[c for c in cases if c["arm"]==name]
        pool=[v for c in rows for v in c["all_frame_age_ms"]]
        prim=[v for c in rows for v in c["all_frame_age_ms"][:60]]
        tail=[v for c in rows for v in c["all_frame_age_ms"][60:]]
        fa=sum(q["fa"][j] for q in neutral)
        timely=sum(p["correct_by_300ms"][j] for p in pairs)
        groups[name]=dict(false_shams=fa,shams=20,upper95_false_sham_rate=cp_upper(fa,20),
            correct_actions_by_300ms=timely,signal_n=20,upper95_failure_rate=cp_upper(20-timely,20),
            color_outcomes=dict(Counter(c["status"] for c in rows if c["color"]!="none")),
            all_age_p95_ms=base.q95(pool),primary_age_p95_ms=base.q95(prim),tail_age_p95_ms=base.q95(tail),
            received=sum(v is not None for v in pool),all_frames=len(pool),primary_frames=len(prim),
            one_period_primary=sum(v is not None and v<=1000/30 for v in prim),
            technical_qualified=sum(c["qualified"] for c in rows),
            mean_route_decode_p95_ms=float(np.mean([c["decode_p95_ms"] for c in rows])),
            fps_range=base.compact([c["fps"] for c in rows])["range"],rtf_range=base.compact([c["rtf"] for c in rows])["range"])
    extra_primary_errors=sum(p["correct_by_300ms"][0] and not p["correct_by_300ms"][1] for p in pairs)
    extra_sham_errors=sum(q["fa"][1] and not q["fa"][0] for q in neutral)
    passed=bool(primary["interval95"][0]>0 and not extra_primary_errors and not extra_sham_errors)
    return dict(primary=primary,host=host,restoration_groups=groups,source_freeze=basefile.name,
                subgroups=dict(mixed=sub(lambda p:p["mixed_frame"] is not None),
                               no_mixture=sub(lambda p:p["mixed_frame"] is None),
                               red=sub(lambda p:p["color"]=="red"),green=sub(lambda p:p["color"]=="green")),
                paired_additional_signal_errors=extra_primary_errors,paired_additional_sham_errors=extra_sham_errors,
                confirmatory_gate=passed,planned_precision=[plan_power(10),plan_power(20)],
                pairs=pairs,neutral=neutral,native_records=cases)


if __name__=="__main__":
    print(json.dumps(summarize(),ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True))
