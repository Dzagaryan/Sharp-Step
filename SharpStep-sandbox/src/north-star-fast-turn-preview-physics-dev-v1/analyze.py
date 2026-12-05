"""Независимая сверка назначений, физического префикса, сенсорных отсечек и геометрии."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
STAND = RUNS.parent
D = json.loads((ROOT/"design.json").read_text())
sys.path[:0] = [str(STAND/"control_gs"),str(STAND/"restoration"),str(RUNS/"north-star-window-policy-v1"),str(STAND)]
from servo_motion import ServoMotion
from window_schedule import decide
from paired_benchmark import CameraTrack
from render import quadrature

previous = RUNS/"north-star-fresh-gs20-motion-dev-v1"
sys.path.append(str(previous))
spec = importlib.util.spec_from_file_location("previous_bridge_score",previous/"score.py")
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)
C = (np.arange(150)+.5)/30
P = np.array(D["primary_window"])

def load_np(fn):
    with np.load(fn) as f:
        return {k:f[k] for k in f}

def first_difference(a,b,t):
    mask=(a!=b).reshape(len(t),-1).any(axis=1)
    return float(t[mask][0]) if mask.any() else None

def profile(x):
    return {"mean":float(np.mean(x)),"p95":float(np.quantile(x,.95))}

def save(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

def subposes(out,z,write):
    t = z["time_s"]
    pos,q = z["camera_position_m"][0],z["camera_orientation_wxyz"][0]
    rot = Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
    def at(times):
        flat = times.ravel()
        pp = np.stack([np.interp(flat,t,column) for column in pos.T],axis=1)
        qq = rot(flat).as_quat()[:,[3,0,1,2]]
        return pp.reshape(*times.shape,3),qq.reshape(*times.shape,4)
    p,q = at(C)
    arrays={"frame_id":np.arange(150),"center_s":C,"center_position":p,"center_orientation":q}
    for ms in D["exposures_ms"]:
        times,weights=quadrature(C,ms,D["subframes"])
        pp,qq=at(times)
        arrays.update({f"times_ms{ms}":times,f"weights_ms{ms}":weights,f"position_ms{ms}":pp,f"orientation_ms{ms}":qq,f"start_ms{ms}":C-ms/2000,f"end_ms{ms}":C+ms/2000})
    path=out/"shutter-poses.npz"
    if write:
        np.savez_compressed(path,**arrays)
    else:
        stored=load_np(path)
        assert stored.keys()==arrays.keys()
        for k in arrays:
            np.testing.assert_array_equal(stored[k],arrays[k])

def analyze_clip(c,folder,write):
    out=ROOT/folder/c["clip_id"]
    z=load_np(out/"physics/trajectory.npz")
    a=load_np(out/"native-events.npz")
    events=json.loads((out/"wire.json").read_text())["events"]
    frames=json.loads((out/"frames.json").read_text())["frames"]
    t=z["time_s"]; ta=a["motor_s"]
    assert np.allclose(t,np.arange(1001)*.005) and np.allclose(ta,np.arange(250)*.020)
    np.testing.assert_allclose(np.diff(a["imu_last_updated_s"]),.005,atol=5e-7,rtol=0)
    np.testing.assert_array_equal(a["joint_applied"],z["joint_target_issued_rad"][0,1:])
    assert len({e["hex"] for e in events})==len({e["sha256"] for e in events})==1
    payload=bytes.fromhex(events[0]["hex"])
    assert json.loads(payload)==c["packet"] and hashlib.sha256(payload).hexdigest()==events[0]["sha256"]
    event={e["kind"]:e for e in events}
    assert set(event)=={"issued","motor","observer"} and all(e["host_s"]>=event["issued"]["host_s"] for e in events)
    receipt={"sim_s":event["observer"]["sim_s"],"packet":json.loads(bytes.fromhex(event["observer"]["hex"]))}
    d0=c["packet"]["apply_sim_s"]; d1=c["packet"]["end_sim_s"]
    applied=(ta>=d0-1e-9)&(ta<d1-1e-9)
    assert applied.sum()==24
    np.testing.assert_allclose(a["body_request"][applied,2],c["packet"]["yaw_rad_s"],atol=1e-7)
    sensor=ServoMotion()
    j=0
    for i,f in enumerate(frames):
        assert f["frame_id"]==i and f["center_s"]==C[i]
        while j<len(t) and t[j]<=f["lock_s"]+1e-9:
            imu=z["imu"][0,j];joint=z["joints"][0,j]
            sensor.telemetry(t[j],imu[:3],imu[3:],joint[:12],joint[12:],z["contacts_n"][0,j]);j+=1
        r=receipt if receipt["sim_s"]<=f["lock_s"]+1e-9 else None
        s=decide(sensor,C[i],"S"); p=decide(sensor,C[i],"C_active",r)
        assert (f["ms_S"],f["ms_P"],f["sensor_ready"],f["score_px"],f["plan_override"])==(s["ms"],p["ms"],s["sensor_ready"],s["score_px"],p["plan_override"])
    subposes(out,z,write)
    rot=Rotation.from_quat(z["camera_orientation_wxyz"][0][:,[1,2,3,0]])
    base=z["camera_position_m"][0]-rot.apply(D["camera_offset_m"])
    velocity=rot[:-1].inv().apply(np.diff(base,axis=0)/.005)
    prefix=(t>=1.22)&(t<1.62-1e-9)
    track=CameraTrack(t,z["camera_position_m"][0],z["camera_orientation_wxyz"][0])
    rays={ms:bridge.optical_range(track,C,ms,276) for ms in (2,8,10,20)}
    changed=[f["frame_id"] for f in frames if f["ms_S"]!=f["ms_P"]]
    w=[{"start":i,"primary":i==48,"range":{str(ms):float(np.mean(ray[i:i+12])) for ms,ray in rays.items()}} for i in range(0,139,12)]
    assert all(f["receipt_sim_s"] is not None for f in np.array(frames,dtype=object)[P])
    row=dict(clip=c["clip_id"],family=c["family"],branch=c["branch"],sensor_measurements=len(t),applied_motor_ticks=len(ta),raw_12d_changes=int(np.any(np.diff(a["raw_actor"],axis=0)!=0,axis=1).sum()),height_min_m=float(base[:,2].min()),tilt_max_deg=float(np.rad2deg(np.arccos(np.clip(rot.as_matrix()[:,2,2],-1,1))).max()),prefix_signed_yaw_rad_s=float(z["imu"][0,prefix,2].mean()),prefix_forward_m_s=float(velocity[prefix[:-1],0].mean()),fork_yaw_rad_s=float(z["imu"][0,(t>=d0)&(t<d1),2].mean()),issued_s=event["issued"]["sim_s"],received_observer_s=receipt["sim_s"],received_motor_s=event["motor"]["sim_s"],first_possible_actuation_s=float(ta[applied][0]),identical_wires=True,changed_frame_ids=changed,changed_public=len(set(changed)&set(P)),changed_before_apply=sum(frames[i]["lock_s"]<d0 for i in changed),cold_frames=sum(not f["sensor_ready"] for f in frames),locked_with_received_plan_public=12,range_public={str(ms):profile(ray[P]) for ms,ray in rays.items()},range_all={str(ms):profile(ray) for ms,ray in rays.items()},windows=w)
    return row,z,a,frames

def compare(x,y):
    rx,z,a,_=x;ry,v,b,_=y
    t=z["time_s"];ta=a["motor_s"]
    result={}
    for k in ("camera_position_m","camera_orientation_wxyz","imu","joints","contacts_n","foot_height_m","foot_position_b_m","joint_target_rad"):
        result[k]=first_difference(z[k][0],v[k][0],t)
    for k in ("body_request","raw_actor","joint_applied"):
        result[k]=first_difference(a[k],b[k],ta)
    for k in result:
        assert result[k] is None or result[k]>=1.62-1e-9
    arrivals={}
    for k,delta,lag in (("imu",20,.020),("joints",4,.020),("contacts_n",2,.005)):
        first=first_difference(z[k][0,::delta],v[k][0,::delta],t[::delta])
        arrivals[k]=None if first is None else first+lag
    earlier = [i for i,(p,q) in enumerate(zip(x[-1],y[-1],strict=True)) if p["ms_P"]!=q["ms_P"] and p["lock_s"] < min(s for s in arrivals.values() if s is not None)-1e-9]
    return dict(left=rx["clip"],right=ry["clip"],first_difference_s=result,first_branch_specific_sensor_delivery_s=arrivals,pairwise_P_diff_before_any_sensor_info=earlier)

def main(write):
    data=[];failed=[]
    for c in D["clips"]:
        if (ROOT/"physical"/c["clip_id"]/"finished.txt").exists():
            data.append(analyze_clip(c,"physical",write))
        else:
            assert (ROOT/"physical"/c["clip_id"]/"failed.txt").is_file()
            failed.append(c["clip_id"])
    pairs=[compare(x,y) for j,x in enumerate(data) for y in data[j+1:] if x[0]["family"]==y[0]["family"]]
    replica=analyze_clip(D["clips"][0],"repeat",write)
    ref=data[0]
    for k in ref[1]:
        np.testing.assert_array_equal(ref[1][k],replica[1][k])
    for k in ref[2]:
        if "host" not in k:
            np.testing.assert_array_equal(ref[2][k],replica[2][k])
    assert ref[-1]==replica[-1] and ref[0]==replica[0]
    out=dict(assigned=9,completed=len(data),failed=failed,frames=len(data)*150,pairs=pairs,clips=[x[0] for x in data],repeat=ref[0]["clip"],total_raw_motor_ticks=250*len(data),total_telemetry=1001*len(data))
    dest=ROOT/"results.json"
    if write:
        save(dest,out)
    else:
        assert json.loads(dest.read_text())==out
if __name__=="__main__":
    main("--write" in sys.argv)
