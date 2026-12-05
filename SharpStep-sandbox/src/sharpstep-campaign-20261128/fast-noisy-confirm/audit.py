"""Independent causal and equal-route arithmetic checks on the intact and censored data."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
import numpy as np
from scipy.stats import t
from score_fast import HERE, SOURCE, compare, field, motion, record, command_streams, predict


def inputs():
    design=motion.read(SOURCE/"design.json")
    weights=dict(np.load(HERE.parent/"fast-noisy-decoder/matched-weights.npz"))
    optics_checked=0;motion_checked=0;max_pose_err=0.;clock_max=0.
    sample_counts=[]
    for spec in design["clips"]:
        key=spec["clip_id"]
        src=SOURCE/"prefix" if key=="34" else SOURCE
        ids=motion.read(src/"design.json")["frame_ids"]
        path=src/"motion"/(key+".npz")
        imu,counts=record(path,ids)
        with np.load(path) as z:
            assert np.allclose(z["imu_available_s"],z["time_s"])
            assert np.array_equal(imu["live_imu"],np.column_stack([-z["imu"][:,1],-z["imu"][:,2],z["imu"][:,0]]))
        # The fast implementation at the established 10 Hz clock reproduces the published fields.
        compare.FRESH=src
        subset=[ids[0],ids[len(ids)//2],ids[-1]]
        slow=record(path,subset,stride=20,lag=.020)
        archive,ancounts=compare.calibration(key,subset)
        assert np.array_equal(field(slow[0]),archive) and np.array_equal(ancounts,slow[1])
        optics_checked+=len(subset)
        state=motion.load_streams(path)
        src_cmd=command_streams(path)
        base,_=predict(state,src_cmd,imu["reference_s"],"close",weights)
        for j,(center,edge) in enumerate(zip(imu["reference_s"],imu["gs_ready"])):
            altered={k:v.copy() for k,v in state.items()}
            for k,delay in (("imu",0),("joints",.020),("contacts_n",.005)):
                altered[k][state["time_s"]+delay>edge+motion.TOL]=9876
            for k in ("camera_position_m","camera_orientation_wxyz"):
                altered[k][:]=np.nan
            altered_cmd={}
            for k,(issue,receipt,values) in src_cmd.items():
                val=values.copy()
                val[receipt>edge+motion.TOL]=-1234
                altered_cmd[k]=(issue,receipt,val)
            ps,_=predict(altered,altered_cmd,np.array([center]),"close",weights)
            for k in ps:
                err=float(np.max(np.abs(base[k][j]-ps[k][0])))
                max_pose_err=max(max_pose_err,err)
                assert err<1e-11
                motion_checked+=1
            times=imu["live_measured"][:counts[j]]
            assert times[-1]<=edge+motion.TOL
            sample_counts.append(int(sum(times>=center-.010-motion.TOL)))
            clock_max=max(clock_max,float(edge-times[-1]))
    return dict(downsampled_published_fields=optics_checked,all_identical=True,
                future_poison_motion_paths=motion_checked,max_motion_diff=max_pose_err,
                actual_fast_packets_within_exposure=[min(sample_counts),max(sample_counts)],
                max_last_fast_sample_age_ms=clock_max*1e3)


def arithmetic():
    published=motion.read(HERE/"results.json")
    groups={"complete44":[], "observed45":[]}
    for f in (HERE/"records").glob("*.json"):
        record=motion.read(f);sample=record["frames"]
        vals=[]
        for fr in sample:
            a,b=[fr["metrics"][k] for k in ("fast_C","first_blind")]
            vals.append(10*math.log10((b["sse"]/b["n"])/(a["sse"]/a["n"])))
        av=mean(vals)
        groups["observed45"].append(av)
        if record["complete"]:
            groups["complete44"].append(av)
    out={}
    for grp,v in groups.items():
        delta=mean(v);half=stdev(v)*t.ppf(.975,len(v)-1)/math.sqrt(len(v))
        dest=published[grp]["effects"]["fast_C-first_blind"]["psnr"]
        assert abs(dest["delta"]-delta)<1e-12 and abs(dest["ci95"][0]-(delta-half))<1e-12
        out[grp]=dict(n=len(v),delta=delta,ci95=[delta-half,delta+half])
    return out


if __name__=="__main__":
    if "--inputs" in sys.argv:
        motion.write(HERE/"input-check.json",inputs())
    else:
        motion.write(HERE/"verification.json",dict(inputs=motion.read(HERE/"input-check.json"),primary=arithmetic()))
