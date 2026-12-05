"""Restore archived ridge heads, independently fit all four heads on the original 40 TRAIN."""
import hashlib
import json
import os
import sys
from pathlib import Path

os.sched_setaffinity(0, {24,25})
for env in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
import numpy as np

ROOT=Path(__file__).resolve().parent
DEV=ROOT.parent/"north-star-motion-dev-v1"
sys.path.insert(0,str(DEV))
import preload
from evaluate import fit, predict, errors

MODES={"B":"body_only","A":"actuation_only","S":"sensors","C":"all"}


def load_gs(clip):
    with np.load(preload.PACKAGE/"motion"/f"{clip}.npz") as z:
        return {k:(a[None] if (a:=z[k]).ndim>=2 else a) for k in z}


def main():
    design=json.loads((preload.PACKAGE/"design.json").read_text())["clips"]
    train=[r["clip_id"] for r in design if r["split"]=="train"]
    val=[r["clip_id"] for r in design if r["split"]=="validation"]
    assert len(train)==40 and len(val)==10
    old=json.loads((DEV/"gs-validation-preload.json").read_text())
    audit={}
    for phase,offset in (("pre_open",-.010),("post_close",.010)):
        heads=preload.train_archive(offset)
        if phase=="pre_open":
            for name,method in MODES.items():
                np.savez(ROOT/f"six-{name}.npz",**heads[method])
        max_diff=0.
        for clip in val:
            z=load_gs(clip)
            data,valid,gold=preload.extract(z,0,z["reference_s"],offset,True)
            for _,method in MODES.items():
                x,prior=data[method]
                pred=np.zeros_like(gold)
                pred[valid]=predict(heads[method],x,prior)
                actual=errors(pred,gold)
                actual["native_projection_rmse_px_at_1m"]=2*actual["proj_rmse_px_1.0m"]
                prev=old[phase]["per_clip"][clip][method]
                delta=max(abs(actual[k]-v) for k,v in prev.items())
                max_diff=max(max_diff,delta)
                assert delta<1e-8,(phase,clip,method,delta)
        audit[phase]=dict(clip_count=10,models=4,metrics_per_model=4,maximum_abs_difference=max_diff,mean_published=old[phase]["mean"])
        print(phase,"verified",max_diff,flush=True)
    rows={n:[] for n in MODES.values()}
    for clip in train:
        z=load_gs(clip)
        ctr=z["reference_s"]
        ctr=ctr[(ctr>.5)&(ctr+.010<=z["time_s"][-1])]
        data,valid,gold=preload.extract(z,0,ctr,-.010,False)
        for m in MODES.values():
            x,prior=data[m]
            rows[m].append((None,[({m:x},prior,gold[valid])]))
    for name,m in MODES.items():
        np.savez(ROOT/f"forty-{name}.npz",**fit(rows[m],m))
    train_sources=preload.split()[0]+[preload.PACKAGE/"motion"/f"{clip}.npz" for clip in train]
    report=dict(archive_validation=audit,train_40_ids=train,train_40_rows_per_method=sum(x[1][0][1].shape[0] for x in rows["body_only"]),
                original_train_native_sha256={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in train_sources},
                model_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob("*.npz"))})
    (ROOT/"model-audit.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
