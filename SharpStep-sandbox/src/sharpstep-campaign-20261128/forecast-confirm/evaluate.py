"""Score all newly assigned families after acquisition, using only frozen model inputs."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.stats import binomtest

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/"fast-imu"))
import motion
from score import compare_geometry,subposes,dataframe,describe
from measure import get_receipt

MODES=("sensor","plan","late","wrong1","wrong2")


def archive(p):
    with np.load(p) as z:return dict(z)


def checksum(p):
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pose_curve(data,centers,offsets):
    x=data["camera_position_m"]
    t=data["time_s"]
    q=data["camera_orientation_wxyz"]
    interp=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
    c=np.asarray(centers)
    rot0=interp(c)
    x0=np.column_stack([np.interp(c,t,col) for col in x.T])
    paths=[]
    for i,center in enumerate(c):
        at=center+offsets
        pos=np.column_stack([np.interp(at,t,col) for col in x.T])
        paths.append(np.column_stack([rot0[i].inv().apply(pos-x0[i]),(rot0[i].inv()*interp(at)).as_rotvec()]))
    return np.stack(paths)


def validate(spec,kind,design):
    directory=H/kind/spec["clip_id"]
    assert (directory/"finished.txt").exists()
    arrays=archive(directory/"physics/trajectory.npz")
    native=archive(directory/"native-events.npz")
    rec=get_receipt(directory)
    bus=motion.read(directory/"wire.json")["events"]
    assert rec["packet"]==spec["packet"] and rec["sim_s"]>=rec["packet"]["issued_sim_s"]
    assert len(bus)==3 and len({v["sha256"] for v in bus})==1
    np.testing.assert_allclose(arrays["time_s"],np.arange(1001)*.005,rtol=0,atol=1e-10)
    np.testing.assert_allclose(native["motor_s"],np.arange(250)*.020,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(native["joint_applied"],arrays["joint_target_issued_rad"][0,1:])
    np.testing.assert_array_equal(native["body_request"],arrays["body_command_m_s_rad_s"][0,1:])
    assert np.all(np.diff(native["step_index"])==1) and np.all(np.diff(native["observed_host_s"])>0)
    assert np.all(native["motor_applied_host_s"]>=native["motor_issued_host_s"])
    f=motion.read(directory/"frames.json")["frames"]
    assert len(f)==150
    for i,record in enumerate(f):
        c=(i+.5)/30
        assert record["frame_id"]==i and abs(record["center_s"]-c)<1e-12
        assert abs(record["lock_s"]-motion.cutoffs(np.array([c]),"pre")[0])<1e-12
    data=motion.load_streams(directory/"physics/trajectory.npz",0)
    rotation=Rotation.from_quat(data["camera_orientation_wxyz"][:,[1,2,3,0]])
    body=data["camera_position_m"]-rotation.apply(design["camera_offset_m"])
    height=float(body[:,2].min())
    tilt=float(np.rad2deg(np.arccos(np.clip(rotation.as_matrix()[:,2,2],-1,1))).max())
    return dict(data=data,native=native,frames=f,rec=rec,record=dict(
                min_height_m=height,max_tilt_deg=tilt,qualified=bool(height>=.15 and tilt<=60),
                pose_count=len(data["time_s"]),issued_12d_count=len(native["joint_applied"]),
                observer_receipt_s=rec["sim_s"],motor_apply_s=rec["packet"]["apply_sim_s"],
                simulator_lead_ms=(rec["packet"]["apply_sim_s"]-rec["sim_s"])*1000,
                wire_host_transit_ms=(rec["host_s"]-next(v for v in bus if v["kind"]=="issued")["host_s"])*1000,
                input_sha256={n:checksum(directory/n) for n in ("wire.json","frames.json","native-events.npz","physics/trajectory.npz")}))


def first_information(branches,start):
    first=[]
    for left,right in combinations(branches,2):
        a,b=left["data"],right["data"]
        tx=a["time_s"]; txa=left["native"]["motor_s"]
        before=tx<start-motion.TOL
        for k in ("camera_position_m","camera_orientation_wxyz","imu","joints","contacts_n"):
            np.testing.assert_array_equal(a[k][before],b[k][before])
        for k in ("raw_actor","body_request","joint_applied"):
            np.testing.assert_array_equal(left["native"][k][txa<start-motion.TOL],right["native"][k][txa<start-motion.TOL])
        pool=[]
        for k,stride,lag in [("imu",1,0.),("joints",4,.020),("contacts_n",2,.005)]:
            changed=np.flatnonzero(np.any(a[k][::stride]!=b[k][::stride],axis=1))
            if changed.size:pool.append(float(tx[changed[0]*stride]+lag))
        first.append(min(pool))
    return min(first),max(first)


def summary(rows):
    g=sorted({r["family"] for r in rows})
    out={}
    for ph in ("pre","close"):
        for metric in ("w2_mse","centered_mse","ordered_mse"):
            values={}
            for name in MODES:
                result=[]
                for fam in g:
                    vals=[r[metric] for r in rows if r["family"]==fam and r["phase"]==ph and r["mode"]==name]
                    if vals:result.append(np.sqrt(np.mean(vals)))
                values[name]=np.array(result)
            if len(values["sensor"])<2:continue
            delta=values["sensor"]-values["plan"]
            # Equal probability for either wrong plan within every branch.
            wrong=np.sqrt(.5*(values["wrong1"]**2+values["wrong2"]**2))
            out[f"{ph}-{metric}"]=dict(sensor=float(values["sensor"].mean()),plan=float(values["plan"].mean()),
                late=float(values["late"].mean()),wrong=float(wrong.mean()),gain=describe(delta),
                correct_vs_wrong=describe(wrong-values["plan"]),family_gain=delta.tolist(),
                families_with_phase_data=len(delta),zero_gains=int((delta==0).sum()))
    return out


def main():
    assert (H/"acquisition-complete.txt").exists()
    d=motion.read(H/"design.json")
    heads=motion.load_heads()
    cases={}
    for spec in d["clips"]:
        cases[spec["clip_id"]]=validate(spec,"physical",d)
    repeat=next(s for s in d["clips"] if s["clip_id"]==d["repeat"])
    again=validate(repeat,"repeat",d)
    first=cases[d["repeat"]]
    for k in first["data"]:np.testing.assert_array_equal(first["data"][k],again["data"][k])
    for k in first["native"]:
        if "host" not in k:np.testing.assert_array_equal(first["native"][k],again["native"][k])
    records=[]
    cursor={}
    offsets=((np.arange(48)+.5)/48-.5)*20/1000
    families={}
    for fam in d["families"]:
        specs=[s for s in d["clips"] if s["family"]==fam["family"]]
        siblings=[cases[s["clip_id"]] for s in specs]
        lower,upper=first_information(siblings,fam["apply"])
        qualified=all(a["record"]["qualified"] for a in siblings)
        families[fam["family"]]=dict(qualified=qualified,first_distinct_s=lower,last_first_distinct_s=upper)
        for seq,spec in enumerate(specs):
            acquired=siblings[seq]
            data,rec=acquired["data"],acquired["rec"]
            ids=[fam["first"],fam["first"]+1]
            c=np.array([acquired["frames"][f]["center_s"] for f in ids])
            ref=pose_curve(data,c,offsets)
            for ph in ("pre","close"):
                cut=motion.cutoffs(c,ph)
                ready=motion.features(data,c,cut,"fast")
                base,response,gains=heads["fast",ph]
                s=motion.sensor(ready,base,gains)
                other=[a["rec"]["packet"] for j,a in enumerate(siblings) if j!=seq]
                packets={"plan":rec,"late":dict(rec,sim_s=float(cut.max()+.010)),
                         "wrong1":dict(rec,packet=other[0]),"wrong2":dict(rec,packet=other[1])}
                p={"sensor":s}
                for key,obs in packets.items():
                    p[key]=s+motion.evaluate_head(motion.plan_features(c,cut,ready[2],obs),response)
                np.testing.assert_array_equal(p["late"],s)
                for j,i in enumerate(ids):
                    for key,path in p.items():
                        curve=subposes(path[j],offsets)
                        err=compare_geometry(curve,ref[j])
                        centered=max(0.,err["w2_mse"]-err["centroid_mse"])
                        records.append(dict(family=fam["family"],clip=spec["clip_id"],frame=i,position=j+1,
                            surface=spec["surface"],clock_phase=fam["phase"],phase=ph,mode=key,
                            cutoff_s=float(cut[j]),time_to_action_ms=float((cut[j]-fam["apply"])*1000),
                            earliest_sensor_branch_s=lower,strictly_common=bool(cut[j]<lower-motion.TOL),
                            all_pairs_distinguishable=bool(cut[j]>=upper-motion.TOL),qualified=qualified,
                            **err,centered_mse=centered))
    assert len(records)==18*3*2*2*5
    dataframe(H/"frames.csv",records)
    output={"all":summary(records)}
    for k,candidates in dict(position=[1,2],surface=["flat","wave","uneven"],clock_phase=[0,1,2],
                             strictly_common=[True,False],qualified=[True]).items():
        for v in candidates:
            subset=[r for r in records if r[k]==v]
            if subset:output[f"{k}_{v}"]=summary(subset)
    a=output["all"]["pre-w2_mse"]
    delta=np.array(a["family_gain"])
    rand=np.random.default_rng(261126577)
    boot=delta[rand.integers(0,len(delta),size=(20000,len(delta)))].mean(1)
    guards=dict(positive_sign_test_p=float(binomtest(int((delta>0).sum()),int((delta!=0).sum()),.5).pvalue),
                bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
                leave_one_family_out_mean=[float(np.delete(delta,i).mean()) for i in range(len(delta))],
                primary_positive=a["gain"]["lo"]>0,primary_above_002=a["gain"]["lo"]>.020)
    motion.write(H/"results.json",dict(families=sorted(families),estimates=output,decisions=guards))
    motion.write(H/"acquisition.json",dict(repeat_trajectory_and_actuation_identical=True,
                  families=families,routes={n:v["record"] for n,v in cases.items()}))


if __name__=="__main__":
    main()
