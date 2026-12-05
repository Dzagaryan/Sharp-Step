"""Block-aware angular-pose comparisons, failure coverage and reference sensitivity."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import t
from data import HERE,STARTS,save

ARMS=("raw","photon","first_blind","deepgyro")
PAIRS=(("raw","first_blind"),("photon","first_blind"),("raw","photon"),("raw","deepgyro"),("first_blind","deepgyro"))


def err(a,b):
    return float(np.rad2deg((Rotation.from_rotvec(a).inv()*Rotation.from_rotvec(b)).magnitude()))


def avg(x):
    return float(np.mean(x)) if x else None


def stats(x):
    if not x:
        return dict(n=0,mean=None,median=None,p90=None)
    return dict(n=len(x),mean=float(np.mean(x)),median=float(np.median(x)),p90=float(np.quantile(x,.9)))


def interval(x):
    if len(x)<2:
        return dict(blocks=len(x),mean=avg(x),ci95=None)
    m=float(np.mean(x));h=float(t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x)))
    return dict(blocks=len(x),mean=m,ci95=[m-h,m+h])


def write_csv(name,rows):
    with (HERE/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main(arms):
    results={};frames=[];paired_rows=[];block_rows=[]
    for ride in ("calibration","holdout"):
        obs={}
        for block in range(6):
            for arm in arms:
                records=json.loads((HERE/"records"/f"{ride}-{block}-{arm}.json").read_text())
                assert [r["slot"] for r in records]==STARTS.tolist()
                for r in records:
                    key=(block,r["slot"])
                    if key in obs:
                        a=next(iter(obs[key].values()))
                        assert a["left_ids"]==r["left_ids"] and a["references"]==r["references"]
                    sol=r["solution"]
                    ref=r["references"];zero=[0.,0.,0.]
                    ang=sol["orientation"] if sol["ok"] else zero
                    r["errors"]={k:err(ang,v) for k,v in ref.items()}
                    r["zero"]=err(zero,ref["nominal"])
                    obs.setdefault(key,{})[arm]=r
                    frames.append(dict(ride=ride,block=block,slot=r["slot"],method=arm,left_start_s=r["left_s"][0],
                                       left_end_s=r["left_s"][-1],span_ms=1000*(r["left_s"][-1]-r["left_s"][0]),
                                       stereo_dt_ms=1000*(r["right_s"]-r["left_s"][0]),zero_deg=r["zero"],
                                       geometric_ok=sol["ok"],reason=sol["reason"],initial=sol["initial"],
                                       final_tracks=sol["tracks"],inliers=sol["inliers"],occupancy=sol["occupancy"],
                                       median_reproj=sol["median_reproj"],angle_error_deg=r["errors"]["nominal"] if sol["ok"] else None,
                                       zero_fallback_error_deg=r["errors"]["nominal"],inverse_error_deg=r["errors"]["inverse"],
                                       wrong_time_error_deg=r["errors"]["wrong_time"]))
        assert len(obs)==36
        means={}
        for arm in arms:
            rows=[v[arm] for v in obs.values()]
            valid=[x for x in rows if x["solution"]["ok"]]
            means[arm]=dict(valid=stats([r["errors"]["nominal"] for r in valid]),
                            zero_on_fail=stats([r["errors"]["nominal"] for r in rows]),
                            zero=stats([r["zero"] for r in rows]),
                            inverse=stats([r["errors"]["inverse"] for r in valid]),
                            wrong_time=stats([r["errors"]["wrong_time"] for r in valid]),
                            better_than_zero=sum(r["errors"]["nominal"]<r["zero"] for r in valid),
                            better_than_inverse=sum(r["errors"]["nominal"]<r["errors"]["inverse"] for r in valid),
                            failure=Counter(r["solution"]["reason"] for r in rows if not r["solution"]["ok"]),
                            initial_landmarks=stats([r["solution"]["initial"] for r in rows]),
                            residual_px=stats([r["solution"]["median_reproj"] for r in valid]))
        pairs={}
        for old,new in PAIRS:
            if old not in arms or new not in arms:
                continue
            name=old+"_minus_"+new;pairs[name]={}
            for mode in ("paired","zero_on_fail"):
                selected=[(r[old],r[new]) for r in obs.values()
                          if mode=="zero_on_fail" or (r[old]["solution"]["ok"] and r[new]["solution"]["ok"])]
                pby={}
                for criterion in next(iter(obs.values()))[old]["errors"]:
                    values=[a["errors"][criterion]-b["errors"][criterion] for a,b in selected]
                    blockmeans=[]
                    for block in range(6):
                        d=[a["errors"][criterion]-b["errors"][criterion] for a,b in selected if a["block"]==block]
                        if d: blockmeans.append(avg(d))
                        if criterion=="nominal":
                            block_rows.append(dict(ride=ride,block=block,comparison=name,selection=mode,n=len(d),delta_deg=avg(d)))
                    value=dict(**stats(values),block_ci=interval(blockmeans),improvements=sum(v>0 for v in values))
                    pby[criterion]=value
                    paired_rows.append(dict(ride=ride,comparison=name,selection=mode,reference=criterion,n=len(values),
                                            mean_deg=avg(values),median_deg=value["median"],block_mean_deg=value["block_ci"]["mean"],
                                            ci95_low=None if value["block_ci"]["ci95"] is None else value["block_ci"]["ci95"][0],
                                            ci95_high=None if value["block_ci"]["ci95"] is None else value["block_ci"]["ci95"][1],
                                            improved=value["improvements"]))
                pairs[name][mode]=pby
        first=[next(iter(v.values())) for v in obs.values()]
        ref_sens={k:stats([err(r["references"]["nominal"],r["references"][k]) for r in first]) for k in first[0]["references"]}
        results[ride]=dict(means=means,comparisons=pairs,reference_change_deg=ref_sens,
                           stereo_offset_ms=stats([1000*abs(x["right_s"]-x["left_s"][0]) for x in first]),
                           duration_ms=stats([1000*(x["left_s"][-1]-x["left_s"][0]) for x in first]))
    prefix="" if tuple(arms)==ARMS else "visual-"
    write_csv(prefix+"windows.csv",frames);write_csv(prefix+"paired.csv",paired_rows);write_csv(prefix+"blocks.csv",block_rows)
    save(prefix+"results.json",results)


if __name__=="__main__":
    main(ARMS[:3] if "--visual" in sys.argv else ARMS)
