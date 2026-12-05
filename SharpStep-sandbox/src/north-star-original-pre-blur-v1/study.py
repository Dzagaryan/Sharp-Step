"""Predict severity of real integrated GS20 outputs using only already delivered inputs."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve
HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
sys.path.insert(0,str(RUNS/"north-star-continuous-stream-dev-v1"))
from summarize import interval

def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,allow_nan=False,ensure_ascii=False,separators=(",",":"))+"\n")
def features(t,vals,cutoff):
    columns=[];previous=None
    for lag in (0,.020,.060,.120):
        at=cutoff-lag
        idx=np.searchsorted(t,at,side="right")-1
        ok=idx>=0
        v=np.zeros((len(at),vals.shape[1]),dtype=float)
        v[ok]=vals[idx[ok]]
        age=np.full(len(at),.12)
        age[ok]=np.minimum(.12,at[ok]-t[idx[ok]])
        assert np.all(age>=0)
        columns.extend((v,abs(v),age[:,None],ok[:,None]))
        if previous is not None:columns.append(previous-v)
        previous=v
    return np.column_stack(columns)
def load(meta):
    corpus=RUNS/"go2-gs-corpus-v1"
    original=read(RUNS/"north-star-original-motion-range-v1"/"scores"/("corpus-"+meta["clip_id"]+".json"))
    with np.load(corpus/meta["motion"]) as z:
        parts=[("B","body_command_available_s","body_command_m_s_rad_s"),("J","joint_target_available_s","joint_target_issued_rad"),
               ("imu","imu_available_s","imu"),("joints","proprioception_available_s","joints"),("feet","proprioception_available_s","contacts_n")]
        inputs={k:(z[t],z[v]) for k,t,v in parts}
        centers=z["reference_s"]
        for issued,received in (("body_command_issued_s","body_command_available_s"),("joint_target_issued_s","joint_target_available_s"),
                                ("proprioception_measured_s","proprioception_available_s"),("imu_measured_s","imu_available_s")):
            assert np.all(z[issued]<=z[received])
    obs=original["data"]["20"];assert len(centers)==len(obs["ray"])==150
    return dict(id=meta["clip_id"],split=meta["split"],center=centers,inputs=inputs,frame=np.array(obs["ray"]),
                window=np.array([w["ray"] for w in obs["windows"]]),quality=obs["windows"])
def build_features(rows,cut,rate):
    out={};audits=0
    for row in rows:
        at=row["center"]-cut/1000
        by={}
        for k,(t,v) in row["inputs"].items():
            step=200//rate if k=="imu" else 1
            t=t[::step];v=v[::step]
            by[k]=features(t,v,at)
            for i in (0,1,53,149):
                mask=t<=at[i]
                np.testing.assert_array_equal(by[k][i],features(t[mask],v[mask],at[i:i+1])[0])
                audits+=1
        arms={"B":["B"],"J":["B","J"],"S":["imu","joints","feet"],"F":["imu","joints","feet","B","J"]}
        out[row["id"]]={m:np.column_stack([by[col] for col in cols]) for m,cols in arms.items()}
    return out,audits
def regress(x,y):
    avg=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-9]=1
    design=(x-avg)/scale;target=np.log1p(y);mu=target.mean()
    gram=design.T@design;gram.flat[::len(gram)+1]+=.01*len(y)
    w=solve(gram,design.T@(target-mu),assume_a="pos")
    return (avg,scale,w,mu)
def display(pred,y,q,windows):
    pred_pos=pred>=q;positive=y>=q
    val=dict(n=len(y),positives=int(positive.sum()),predicted=int(pred_pos.sum()),tp=int((pred_pos&positive).sum()),
             fp=int((pred_pos&~positive).sum()),mae=float(np.abs(pred-y).mean()))
    val["tpr"]=float(pred_pos[positive].mean()) if positive.any() else None
    val["fpr"]=float(pred_pos[~positive].mean()) if (~positive).any() else None
    if windows is not None:
        good=[(i,w["scores"]) for i,w in enumerate(windows) if w["support"]]
        val["epe_potential"]=float(np.mean([float(pred_pos[i])*(w["raw"]["epe"]-w["sharp"]["epe"]) for i,w in good])) if good else None
        val["retention_potential"]=float(np.mean([float(pred_pos[i])*(w["sharp"]["retention"]-w["raw"]["retention"]) for i,w in good])) if good else None
    return val
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    corpus=RUNS/"go2-gs-corpus-v1"
    rows=[load(m) for m in read(corpus/"manifest.json")["clips"]]
    threshold=read(RUNS/"north-star-original-motion-range-v1"/"results.json")["train_q75_px192"]
    train=[r for r in rows if r["split"]=="train"]
    assert len(train)==40
    aggregate={};dossiers={};tests=0
    for cut in (20,10):
        for hz in (200,50,10):
            features_for,audits=build_features(rows,cut,hz);tests+=audits
            for kind in ("frame","window"):
                ind=np.arange(150) if kind=="frame" else np.arange(0,144,12)
                y=np.concatenate([r[kind] for r in train])
                weights={m:regress(np.concatenate([features_for[r["id"]][m][ind] for r in train]),y) for m in ("B","J","S","F")}
                tag=f"{kind}-{cut}ms-{hz}Hz"
                records={}
                for r in rows:
                    ytrue=r[kind];truthwindows=r["quality"] if kind=="window" else None
                    outputs={"mean":np.full(len(ind),y.mean())}
                    for m,(avg,scale,w,mu) in weights.items():
                        x=features_for[r["id"]][m][ind]
                        outputs[m]=np.maximum(0.,np.expm1((x-avg)/scale@w+mu))
                    measures={m:display(p,ytrue,threshold,truthwindows) for m,p in outputs.items()}
                    records[r["id"]]=dict(split=r["split"],metrics=measures,predictions={m:p.tolist() for m,p in outputs.items()})
                dossiers[tag]=records
                aggregate[tag]={}
                for split in ("train","validation","test"):
                    rs=[v["metrics"] for v in records.values() if v["split"]==split];stat={}
                    fields=["mae","tpr","fpr"]+(["epe_potential","retention_potential"] if kind=="window" else [])
                    for m in ("mean","B","J","S","F"):
                        entry={f:interval([r[m][f] for r in rs if r[m][f] is not None]) for f in fields}
                        entry.update({f:sum(r[m][f] for r in rs) for f in ("n","positives","predicted","tp","fp")});stat[m]=entry
                    for a,b in (("S","F"),("B","J"),("mean","J"),("J","F")):
                        stat[a+" → "+b]={f:interval([(1 if f in ("mae","fpr") else -1)*(r[a][f]-r[b][f]) for r in rs if r[a][f] is not None and r[b][f] is not None]) for f in fields}
                    aggregate[tag][split]=stat
    write(out/"results.json",dict(threshold=threshold,prefix_checks=tests,conditions=aggregate))
    write(out/"predictions.json",dossiers)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=HERE)
    main(ap.parse_args().out)
