"""Summarize block-paired timing effects and scoring of absolute versus within-slot predictions."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent

def corr(x,y):
    a=x.ravel()
    b=y.ravel()
    if np.std(a)<1e-13 or np.std(b)<1e-13:return None
    return float(np.corrcoef(a,b)[0,1])

def r2(y,p,base):
    return float(1-np.sum((y-p)**2)/np.sum((y-base)**2))

def predictability(rows):
    y=np.array([[int(r[k]) for k in ("y0","y1","y2")] for r in rows],dtype=float)
    p=np.array([[float(r[k]) for k in ("p0","p1","p2")] for r in rows])
    scene=y.mean(1)
    residual=y-scene[:,None]
    forecast=np.array([float(r["pred_scene"]) for r in rows])
    persistence=np.array([float(r["latest_quality"]) if r["latest_quality"] else np.nan for r in rows])
    good=np.isfinite(persistence)
    return dict(slots=len(rows),between_scene_variance=float(np.var(scene)),
                within_slot_variance_share=float(np.mean(residual**2)/np.var(y)),
                scene_r=corr(scene,forecast),scene_r2=r2(scene,forecast,scene.mean()),
                scene_mae=float(np.mean(abs(scene-forecast))),
                persistence_scene_r=corr(scene[good],persistence[good]),
                persistence_scene_r2=r2(scene[good],persistence[good],scene[good].mean()),
                centered_r=corr(residual,p),centered_r2_vs_zero=r2(residual,p,0.),
                centered_mae=float(np.mean(abs(residual-p))),
                uncentered_candidate_r=corr(y,forecast[:,None]+p),
                prior_score_available=int(good.sum()))

def metric(rows):
    values=np.array([int(r["selected_score"]) for r in rows])
    gap=np.concatenate([np.diff([float(r["frame_s"]) for r in rows if int(r["block"])==b])
                        for b in sorted({int(r["block"]) for r in rows})])
    report=dict(mean=float(values.mean()),p10=float(np.percentile(values,10)),n=len(values),
                fps=float(1/gap.mean()),minimum_gap_ms=float(gap.min()*1e3),
                p95_gap_ms=float(np.percentile(gap,95)*1e3),maximum_gap_ms=float(gap.max()*1e3))
    if rows[0]["pred_scene"]:
        a=np.array([float(r["latest_age_ms"]) for r in rows if r["latest_age_ms"]])
        report.update(predictability=predictability(rows),age_ms_median_p95=np.quantile(a,[.5,.95]).tolist(),
                      most_recent_previous_available=sum(int(r["latest_slot"])==int(r["slot"])-1 for r in rows if int(r["slot"])>0),
                      no_history=sum(int(r["latest_slot"])<0 for r in rows))
    return report

def paired(a,b,ideal):
    assert [(r["block"],r["slot"]) for r in a]==[(r["block"],r["slot"]) for r in b]
    score=lambda p:np.array([int(r["selected_score"]) for r in p])
    av,bv=score(a),score(b)
    changed=np.array([x["choice"]!=y["choice"] for x,y in zip(a,b)])
    groups=np.array([int(r["block"]) for r in a])
    de=av-bv
    means=np.array([de[groups==g].mean() for g in np.unique(groups)])
    h=float(t.ppf(.975,len(means)-1)*means.std(ddof=1)/np.sqrt(len(means))) if len(means)>1 else None
    return dict(mean=float(de.mean()),relative_pct=float(100*de.mean()/bv.mean()),
                p10_delta=float(np.percentile(av,10)-np.percentile(bv,10)),
                changed=int(changed.sum()),changed_better=int((de[changed]>0).sum()),
                changed_tied=int((de[changed]==0).sum()),changed_worse=int((de[changed]<0).sum()),
                blocks_positive=int((means>0).sum()),block_means=means.tolist(),
                block_ci95=[float(de.mean()-h),float(de.mean()+h)] if h is not None else None)

def run(ride):
    with (HERE/f"{ride}-choices.csv").open() as f:closed=list(csv.DictReader(f))
    with (HERE/f"{ride}-same-history.csv").open() as f:common=list(csv.DictReader(f))
    blocks=sorted({int(r["block"]) for r in closed})
    modes=sorted({r["method"] for r in closed})
    assert all(sum(r["method"]==m and int(r["delay_ms"])==10 for r in closed)==480*len(blocks) for m in modes)
    comparisons=[("vision","imu"),("vision","score"),("score","imu"),("vision","periodic"),("vision","gyro_stereo"),
                 ("imu","periodic"),("gyro_stereo","periodic"),("future_max_stereo","periodic")]
    if "vision_targets" in modes:comparisons+=[("vision_targets","vision")]
    report={}
    for b in [*blocks,"all"]:
        group=[r for r in closed if b=="all" or int(r["block"])==b]
        hist=[r for r in common if b=="all" or int(r["block"])==b]
        info={}
        for delay in [10,20]:
            by={m:[r for r in group if r["method"]==m and int(r["delay_ms"])==delay] for m in modes}
            measures={m:metric(rs) for m,rs in by.items()}
            base=measures["periodic"]["mean"]
            reserve=measures["future_max_stereo"]["mean"]-base
            for m,v in measures.items():v["headroom_fraction"]=(v["mean"]-base)/reserve
            contrasts={a+"-"+c:paired(by[a],by[c],by["future_max_stereo"]) for a,c in comparisons}
            info[str(delay)]=dict(metrics=measures,paired=contrasts)
        info["same_history"]={mode:predictability([r for r in hist if r["method"]==mode]) for mode in
                              sorted({r["method"] for r in hist})}
        report[str(b)]=info
    (HERE/f"{ride}-results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run(sys.argv[1])
