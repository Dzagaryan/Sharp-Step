"""Replay each decision after overwriting future values, then re-aggregate the primary endpoint."""
import csv
import math
from statistics import mean, stdev
import sys
import numpy as np
from scipy.stats import t
from issued import HERE, motion, command_streams, predict


def causal():
    fresh=HERE.parent/"rgb-confirm"
    design=motion.read(fresh/"design.json")
    weights=dict(np.load(HERE/"matched-weights.npz"))
    maxerr=0.;n=0; ready=0;snapshots=[]
    for spec in design["clips"]:
        path=fresh/"motion"/(spec["clip_id"]+".npz")
        state=motion.load_streams(path)
        src=command_streams(path)
        with np.load(path) as z:
            centers=z["reference_s"][design["frame_ids"]]
        for phase in motion.PHASES:
            original, valid=predict(state,src,centers,phase,weights)
            for j,(c,cut) in enumerate(zip(centers,motion.cutoffs(centers,phase))):
                changed={k:v.copy() for k,v in state.items()}
                for k,delay in (("imu",0.),("joints",.020),("contacts_n",.005)):
                    changed[k][state["time_s"]+delay>cut+motion.TOL]=-2345
                for k in ("camera_position_m","camera_orientation_wxyz"):
                    changed[k][:]=np.nan
                poisoned={}
                for k,(issue,receipt,values) in src.items():
                    vals=values.copy()
                    vals[receipt>cut+motion.TOL]=-3456
                    poisoned[k]=(issue,receipt,vals)
                    ix=np.flatnonzero(receipt<=cut+motion.TOL)[-1]
                    snapshots.append(dict(clip=spec["clip_id"],frame=design["frame_ids"][j],phase=phase,
                                          channel=k,cutoff_s=float(cut),last_issued_s=float(issue[ix]),
                                          last_received_s=float(receipt[ix]),age_ms=float(1000*(cut-issue[ix]))))
                rerun, ok=predict(changed,poisoned,np.array([c]),phase,weights)
                assert ok[0]==valid[j]
                for k,p in rerun.items():
                    err=float(np.abs(original[k][j]-p[0]).max())
                    assert err<1e-11
                    maxerr=max(maxerr,err);n+=1
                ready+=int(ok[0])
    with (HERE/"command-clocks.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(snapshots[0]));w.writeheader();w.writerows(snapshots)
    return dict(pose_forecasts=n,complete_cutoffs=ready,total_cutoffs=n//3,
                poisoned_field_max_difference=maxerr,packet_snapshots=len(snapshots),
                last_command_age_ms=[min(v["age_ms"] for v in snapshots),max(v["age_ms"] for v in snapshots)])


def primary():
    rows=list(csv.DictReader((HERE/"frames.csv").open()))
    result=motion.read(HERE/"results.json")
    routeids=sorted({r["clip"] for r in rows})
    delta=[]
    for clip in routeids:
        vals={}
        for mode in ("close_issued","blind"):
            rr=[r for r in rows if r["clip"]==clip and r["mode"]==mode]
            assert len(rr)==15
            vals[mode]=mean(10*math.log10(255**2/float(r["mse"])) for r in rr)
        delta.append(vals["close_issued"]-vals["blind"])
    lo=mean(delta)-stdev(delta)*t.ppf(.975,14)/math.sqrt(15)
    pub=result["all"]["contrasts"]["close_issued-blind"]["psnr"]
    assert abs(mean(delta)-pub["delta"])<1e-12 and abs(lo-pub["ci95"][0])<1e-12
    return dict(mean_delta_db=mean(delta),ci95_lower=lo,positives=sum(x>0 for x in delta),routes=len(delta))


if __name__=="__main__":
    if "--motion" in sys.argv:
        motion.write(HERE/"causal-check.json",causal())
    else:
        motion.write(HERE/"verification.json",dict(causal=motion.read(HERE/"causal-check.json"),primary=primary()))
