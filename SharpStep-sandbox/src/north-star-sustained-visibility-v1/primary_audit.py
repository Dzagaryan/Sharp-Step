"""Reconstruct the accrued geometry flags, route supports and extreme bounds independently."""
import os
import sys
os.sched_setaffinity(0,{24,25})
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
from diagnose import ROOT,SRC,N,read,save


def touches(xyz,lo,hi):
    a=xyz[:-1]
    d=xyz[1:]-a
    start=np.zeros(len(a))
    stop=np.ones(len(a))
    possible=np.ones(len(a),bool)
    for ax in range(3):
        parallel=np.abs(d[:,ax])<1e-15
        possible &= ~parallel | ((a[:,ax]>=lo[ax]) & (a[:,ax]<=hi[ax]))
        speed=np.where(parallel,1.,d[:,ax])
        left=(lo[ax]-a[:,ax])/speed
        right=(hi[ax]-a[:,ax])/speed
        start=np.maximum(start,np.where(parallel,-np.inf,np.minimum(left,right)))
        stop=np.minimum(stop,np.where(parallel,np.inf,np.maximum(left,right)))
    return np.count_nonzero(possible & (start<=stop))


def main():
    d=read(SRC/"design.json");pub=read(SRC/"summary.json");aggregate=read(ROOT/"summary.json")
    assert len(d["order"])==50
    rows={};flags={}
    for clip,arm in d["order"]:
        key=clip+"/"+arm
        folder=SRC/"cases"/f"{clip}-{arm}"
        assert (folder/"load-after.txt").is_file()
        stage=pub["cases"][key]
        if (folder/"failed-exit-code.txt").is_file():
            assert stage["status"]=="acquisition_failed"
            rows[key]=None; flags[key]="acquisition_failed"; continue
        c=read(folder/"vision/controller.json")["scene"]
        with np.load(folder/"physics/trajectory.npz") as z:
            pos=(z["camera_position_m"][0]-c["world_origin_m"])@c["scene_to_world_R"]
        unsafe=any(touches(pos,np.array(obj["min_m"])-.01,np.array(obj["max_m"])+.01) for obj in c["objects"])
        unsafe=unsafe or bool(np.any(pos<c["bounds_min_m"]) or np.any(pos>c["bounds_max_m"]))
        unsafe=unsafe or bool(read(folder/"physics/metadata.json")["reset_environments"])
        assert not unsafe==stage["physics"]["geometry_and_reset_pass"]
        q=stage["quality"]["methods"]["output"]
        support=sum(v["eligible"] for v in stage["quality"]["windows"])
        assert q["eligible"]==support
        epe=q["sum_endpoint_error"]/support if support else None
        if epe is not None:
            assert abs(epe-q["endpoint_px192"])<1e-12 and 0<=epe<=2
        bad=unsafe or bool(stage["quality"]["invalid_depth_frames"]) or not support
        assert bool(not bad)==stage["valid_primary"]
        rows[key]=None if bad else epe
        flags[key]="invalid" if bad else "valid"
    bounds=[];pairs=0
    for spec in d["clips"]:
        clip=spec["clip_id"]
        c,s=(rows[clip+"/"+a] for a in d["arms"])
        cn=(0.,2.) if c is None else (c,c)
        sn=(0.,2.) if s is None else (s,s)
        bounds.append((sn[0]-cn[1],sn[1]-cn[0]))
        pairs+=bool(c is not None and s is not None)
    observed=np.mean(bounds,axis=0).tolist()
    assert np.allclose(observed,pub["primary"]["gain_bounds_px"],rtol=0,atol=1e-13)
    assert pairs==pub["primary"]["valid_pairs"] and not pub["primary"]["primary_confirmed"]
    rescored={}
    for arm in d["arms"]:
        v=aggregate[arm];primary=pub["arms"][arm]
        assert v["assigned"]==22500 and v["used"]==primary["n_applied"] and v["within_33ms"]==primary["within_period"]
        assert v["all_assignment_actuator_age_ms"]["p95"] is None and primary["all_assigned_p95_ms_unverified_as_infinite"] is None
        rescored[arm]=dict(assigned=v["assigned"],physically_used=v["used"],within_period=v["within_33ms"],all_p95="+infinity")
    save(ROOT/"independent-primary-audit.json",dict(valid_pairs=pairs,assigned_pairs=25,epe_gain_range_px=observed,
        computed_native_segment_geometry_on=sum(v!="acquisition_failed" for v in flags.values()),geometry_and_track_support=flags,
        source_of_track_values="Registered scorer sums/defined windows; their denominators and arithmetic were reconstructed, not independently retracked here.",
        raw_clock_denominators=rescored,registered_primary_confirmed=False,published_summary_agrees=True))


if __name__=="__main__":
    main()
