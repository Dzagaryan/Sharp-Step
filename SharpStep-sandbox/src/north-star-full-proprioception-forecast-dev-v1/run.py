"""Assess full-resolution measured joint history against the issued target history."""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "north-star-wide-modality-forecast-dev-v1"
SOURCE = HERE.parent / "north-star-issued-command-origin-dev-v1"
sys.path.insert(0,str(OLD))
spec=importlib.util.spec_from_file_location("prior_fit",OLD/"run.py")
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
feat=prior.feat
MODES=("R","RS","RQ","RSfull","RSfullQ","qpos","Q","Rqpos")
CONTRASTS=(("RSfull","RS"),("RSfullQ","RSfull"),("RSfull","RQ"),("RSfullQ","RQ"),
           ("Q","qpos"),("RQ","Rqpos"),("Rqpos","R"),("RSfull","Rqpos"),("RQ","RS"))
def route_data(split,base,stem,alternate):
    path=base/"cases"/(stem+"-base")
    with np.load(path/"physics/trajectory.npz") as z:
        sample=z["time_s"][::4];delivered=sample+.020;joint=z["joints"][0,::4].astype(float)
        issued=z["joint_target_issued_s"];targets=z["joint_target_issued_rad"][0].astype(float)
        ok=issued>=0;issued=issued[ok];targets=targets[ok]
    records=feat.examples(split,stem)
    for row in records:
        old=row["x"];x={k:np.asarray(old[k]) for k in ("R","RS") if k in old}
        row["common0"]=prior.common(row);row["x"]=x
        k=row["tick"]
        if k is None:
            row["clock"]=None;continue
        now=k/50
        # Alternate path uses a streaming scan over timestamps, with direct sum of 5 vectors.
        if alternate:
            isens=[i for i,t in enumerate(delivered) if t<=now+1e-10][-5:]
            icmd=[i for i,t in enumerate(issued) if t<now-1e-8][-5:]
        else:
            j=int(np.searchsorted(delivered,now+1e-10,side="right"))
            c=int(np.searchsorted(issued,now-1e-8,side="left"))
            isens=list(range(max(0,j-5),j));icmd=list(range(max(0,c-5),c))
        clock=dict(use_s=now);row["clock"]=clock
        if len(icmd)==5:
            hist=targets[icmd]
            target=np.r_[hist[-1],sum(hist)/5 if alternate else hist.mean(0)]
            np.testing.assert_array_equal(target,np.r_[old["J"][1:13],old["J"][14:26]])
            x["Q"]=target
            clock.update(issue_first_s=float(issued[icmd[0]]),issue_last_s=float(issued[icmd[-1]]))
            if "R" in x:x["RQ"]=np.r_[x["R"],target]
        if len(isens)<5:continue
        hist=joint[isens];cur=hist[-1];avg=sum(hist)/5 if alternate else hist.mean(0)
        qonly=np.r_[cur[:12],avg[:12]]
        x["qpos"]=qonly
        clock.update(sample_first_s=float(sample[isens[0]]),sample_last_s=float(sample[isens[-1]]),
                     delivered_first_s=float(delivered[isens[0]]),delivered_last_s=float(delivered[isens[-1]]))
        if "R" in x:x["Rqpos"]=np.r_[x["R"],qonly]
        if "RS" in x:
            rgb_imu,red,contact=x["RS"][:11],x["RS"][11:17],x["RS"][17:]
            np.testing.assert_array_equal(np.r_[cur[:12].reshape(3,4).mean(1),cur[12:].reshape(3,4).mean(1)],red)
            assert len(contact)==4
            x["RSfull"]=np.r_[rgb_imu,cur,avg,contact]
            if "Q" in x:x["RSfullQ"]=np.r_[x["RSfull"],x["Q"]]
    return records

def run(out,alternate):
    out.mkdir(exist_ok=True,parents=True)
    rows={}
    for split,base in [("TRAIN",feat.W),("DEV",feat.A)]:
        rows[split]=[r for s in feat.read(base/"design.json")["clips"] for r in route_data(split,base,s["clip_id"],alternate)]
        for r in rows[split]:
            r["common"]=r["common0"] and all(k in r["x"] for k in MODES)
            assert r["common"]==r["common0"]
    fit={};models=dict(feat.read(OLD/"fitted.json"),**{k:v for k,v in feat.read(SOURCE/"models.json").items() if k in ("Q","RQ")})
    for k in MODES:
        train=[(r["x"][k],r["y"]) for r in rows["TRAIN"] if r["common"]]
        assert len(train)==282
        fit[k]=prior.fit(train,0)
        if k in models:
            for comp,v in fit[k].items():np.testing.assert_allclose(v,models[k][comp],rtol=0,atol=1e-12)
    predicted={};scores={};paired={}
    for split,data in rows.items():
        records=[dict(route=r["route"],frame=r["i"],tick=r["tick"],label=r["y"],common=r["common"],clock=r["clock"],
                      risk={k:prior.probability(fit[k],v) for k,v in r["x"].items()}) for r in data]
        predicted[split]=records;scores[split]={}
        for support in ("common","own"):
            rr=[r for r in records if support=="own" or r["common"]]
            group={}
            for k in MODES:
                active=[r for r in rr if k in r["risk"]]
                def score(q):return prior.metrics([r["label"] for r in q],[r["risk"][k] for r in q])
                group[k]=dict(pooled=score(active),routes={rid:score([r for r in active if r["route"]==rid]) for rid in sorted(set(r["route"] for r in rr))})
            scores[split][support]=group
    g=scores["DEV"]["common"]
    for a,b in CONTRASTS:
        paired[a+" vs "+b]={}
        for metric in ("log_loss","brier","auc","ap"):
            factor=-1 if metric in ("log_loss","brier") else 1
            values={rid:(v[metric]-g[b]["routes"][rid][metric])*factor for rid,v in g[a]["routes"].items() if v[metric] is not None}
            paired[a+" vs "+b][metric]=dict(routes_data=values,**prior.stat(list(values.values())))
    summary={}
    for split,data in predicted.items():
        times=[r["clock"] for r in data if r["common"]]
        def ms(last,first):return np.percentile([(r[last]-r[first])*1000 for r in times],[0,50,100]).tolist()
        summary[split]=dict(common=len(times),issue_age_ms=ms("use_s","issue_last_s"),sensor_age_ms=ms("use_s","sample_last_s"),
            delivery_headroom_ms=ms("use_s","delivered_last_s"),capture_minus_issue_ms=ms("sample_last_s","issue_last_s"),
            command_history_ms=ms("issue_last_s","issue_first_s"),sensor_history_ms=ms("sample_last_s","sample_first_s"))
    for name,document in [("models",fit),("predictions",predicted),("results",dict(dims={k:len(m["mean"]) for k,m in fit.items()},clocks=summary,scores=scores,paired=paired))]:
        prior.out(out/(name+".json"),document)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=HERE);ap.add_argument("--alternate",action="store_true");a=ap.parse_args();run(a.out,a.alternate)
