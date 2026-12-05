"""Independent geometric scorer, aggregation, receipt censoring and input audit."""
from collections import defaultdict
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation,Slerp
from scipy.stats import t

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/"fast-imu"))
import motion


def project(track):
    xx,yy=np.meshgrid(np.linspace(-75,75,9),np.linspace(-41,41,7))
    samples=np.column_stack([np.ones(63),-xx.ravel()/138,-yy.ravel()/138])
    local=(samples[None]-track[:,:3,None].transpose(0,2,1))@Rotation.from_rotvec(track[:,3:]).as_matrix()
    return -138*local[:,:,1:]/local[:,:,:1]


def w2(a,b):
    ga,gb=project(a),project(b)
    rays=[]
    for k in range(63):
        dist=np.sum((ga[:,None,k,:]-gb[None,:,k,:])**2,axis=-1)
        i,j=linear_sum_assignment(dist)
        rays.append(np.mean(dist[i,j]))
    return float(np.mean(rays))


def truth(data,c,tau):
    times=data["time_s"]
    x=data["camera_position_m"]
    q=data["camera_orientation_wxyz"]
    where=c+tau
    xyz=np.stack([np.interp(where,times,row)-np.interp(c,times,row) for row in x.T],axis=1)
    interp=Slerp(times,Rotation.from_quat(q[:,[1,2,3,0]]))
    r0=interp([c])[0].inv()
    return np.column_stack([r0.apply(xyz),(r0*interp(where)).as_rotvec()])


def main():
    with (H/"frames.csv").open() as f:
        reference={(r["clip"],int(r["frame"]),r["mode"]):float(r["w2_mse"]) for r in csv.DictReader(f) if r["phase"]=="pre"}
    design=motion.read(H/"design.json")
    params=motion.load_heads()["fast","pre"]
    tx=(np.arange(48)+.5)*(.020/48)-.010
    errors=defaultdict(lambda:defaultdict(list));maxdiff=0.;n=0
    for s in design["clips"]:
        root=H/"physical"/s["clip_id"]
        data=motion.load_streams(root/"physics/trajectory.npz",0)
        pkt=motion.packet(root)
        for i in [s["first_frame"],s["first_frame"]+1]:
            logged=motion.read(root/"frames.json")["frames"][i]
            cs=np.array([logged["center_s"]])
            cut=np.array([logged["lock_s"]])
            poisoned=dict(data)
            for name,delay in [("imu",0.),("joints",.020),("contacts_n",.005)]:
                v=data[name].copy()
                v[data["time_s"]+delay>cut[0]+1e-12]=1234.
                poisoned[name]=v
            allowed=motion.features(poisoned,cs,cut,"fast")
            for a,b in zip(allowed,motion.features(data,cs,cut,"fast")):
                np.testing.assert_array_equal(a,b)
            base,p,g=params
            s0=motion.sensor(allowed,base,g)
            x=motion.plan_features(cs,cut,allowed[2],pkt)
            delayed=motion.plan_features(cs,cut,allowed[2],dict(pkt,sim_s=cut[0]+.01))
            np.testing.assert_array_equal(motion.evaluate_head(delayed,p),np.zeros_like(s0))
            target=truth(data,cs[0],tx)
            for key,pose in (("sensor",s0),("plan",s0+motion.evaluate_head(x,p))):
                predicted=np.stack([np.interp(tx,motion.NODES,axis) for axis in pose[0].T],axis=1)
                v=w2(predicted,target)
                maxdiff=max(maxdiff,abs(v-reference[s["clip_id"],i,key]))
                errors[s["family"]][key].append(v)
            n+=1
    diff=np.array([np.sqrt(np.mean(e["sensor"]))-np.sqrt(np.mean(e["plan"])) for e in errors.values()])
    assert len(diff)==18 and n==108 and maxdiff<1e-10
    delta=diff.mean()
    margin=t.ppf(.975,len(diff)-1)*np.std(diff,ddof=1)/np.sqrt(len(diff))
    expected=motion.read(H/"results.json")["estimates"]["all"]["pre-w2_mse"]["gain"]
    np.testing.assert_allclose([delta,delta-margin,delta+margin],[expected[k] for k in ("mean","lo","hi")],rtol=0,atol=1e-10)
    motion.write(H/"verification.json",dict(families=len(diff),paired_frames=n,poisoned_inputs=n,
                 independently_scored_paths=n*2,max_frame_mse_diff=maxdiff,
                 primary_gain=delta,primary_ci95=[delta-margin,delta+margin]))


if __name__=="__main__":
    main()
