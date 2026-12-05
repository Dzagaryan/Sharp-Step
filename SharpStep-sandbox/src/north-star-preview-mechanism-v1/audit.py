"""Held-out paired exogenous yaw mechanism at the Photon camera trigger, without executing physics."""
import hashlib
import json
import os
from pathlib import Path
import sys
os.sched_setaffinity(0,{24,25})
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
sys.path[:0]=[str(RUNS.parent/"control_gs"),str(RUNS.parent/"restoration")]
from servo_motion import ServoMotion,OFFSETS
from motion_pilot import projected_pixels
from preview_api import feature,correction,setpoint

TRAIN=RUNS/"research-isaac5-cpu-v1"
TEST=RUNS/"research-scope-v1"
METHODS=("S","issued","preview60")


def read(p):
    return json.loads(p.read_text())


def write(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.item())+"\n")


def path(spec,train):
    base=TRAIN/"recordings" if train else TEST/"fork_confirmation_recordings"
    return base/f"exposure-restoration-state-{spec['surface']}-{spec['seed']}"/"data/trajectories.npz"


def load(spec,train):
    f=path(spec,train)
    m=read(f.with_name("metadata.json"))
    assert [a["branch"] for a in m["runs"]]==["steady","change"]
    with np.load(f) as z:
        d={k:z[k] for k in ("time_s","body_command_m_s_rad_s","body_command_issued_s","body_command_available_s",
             "body_command_policy_use_s","joint_target_issued_s","joint_target_issued_rad","imu","joints","contacts_n",
             "camera_position_m","camera_orientation_wxyz")}
    ix=np.flatnonzero(np.any(d["body_command_m_s_rad_s"][1]!=d["body_command_m_s_rad_s"][0],axis=1))
    event=float(d["body_command_issued_s"][ix[0]])
    assert abs(event-spec["onset_s"])<1e-10
    assert np.all(d["body_command_m_s_rad_s"][1,:,:2]==d["body_command_m_s_rad_s"][0,:,:2])
    assert np.all(d["body_command_m_s_rad_s"][0,:,2]==0.)
    for k in ("imu","joints","contacts_n","camera_position_m","camera_orientation_wxyz"):
        assert np.array_equal(d[k][0,d["time_s"]<event-1e-9],d[k][1,d["time_s"]<event-1e-9]),k
    for k,tname in (("body_command_m_s_rad_s","body_command_issued_s"),("joint_target_issued_rad","joint_target_issued_s")):
        mask=d[tname]<event-1e-9
        np.testing.assert_array_equal(d[k][0,mask],d[k][1,mask])
    d["event"]=event;d["first_cmd_ix"]=ix[0]
    d["source_sha256"]=hashlib.sha256(f.read_bytes()).hexdigest()
    d["packets"]=[dict(arrived_s=event-.060,starts_s=event,yaw_rad_s=amp,ramp_s=.20,initial_yaw=0.,end_s=None)
                  for amp in (0.,spec["amplitude"])]
    for b,packet in enumerate(d["packets"]):
        vals=setpoint(packet,d["body_command_policy_use_s"])
        np.testing.assert_allclose(vals,d["body_command_m_s_rad_s"][b,:,2],atol=1e-6,rtol=0)
    return d


def true_tracks(d,centers,offsets):
    t=d["time_s"]
    q=centers[:,None]+offsets
    out=[]
    for b in (0,1):
        xyz=np.stack([np.interp(q,t,col) for col in d["camera_position_m"][b].T],axis=2)
        rot=Slerp(t,Rotation.from_quat(d["camera_orientation_wxyz"][b][:,[1,2,3,0]]))(q.ravel()).as_matrix().reshape(len(centers),len(offsets),3,3)
        mid=len(offsets)//2
        inv=rot[:,mid].transpose(0,2,1)
        p=np.einsum("bij,btj->bti",inv,xyz-xyz[:,mid:mid+1])
        a=Rotation.from_matrix((inv[:,None]@rot).reshape(-1,3,3)).as_rotvec().reshape(p.shape)
        out.append(np.concatenate((p,a),axis=2))
    return np.stack(out)


def baseline(d,centers,locks):
    output=[]
    for b in (0,1):
        head=ServoMotion()
        # Feed only actually sampled telemetry. The estimator enforces arrival delays per channel.
        j=0;pred=[]
        for c,l in zip(centers,locks):
            while j<len(d["time_s"]) and d["time_s"][j]<=l+1e-12:
                imu=d["imu"][b,j];joint=d["joints"][b,j]
                head.telemetry(d["time_s"][j],imu[:3],imu[3:],joint[:12],joint[12:],d["contacts_n"][b,j]);j+=1
            pred.append(head.predict(c,l,mode="S_joint"))
            assert head.last_valid
        output.append(pred)
    return np.array(output)


def yaw_curves(d,centers,locks,m):
    arr=d["body_command_available_s"]
    out=[]
    for b in (0,1):
        yaw=d["body_command_m_s_rad_s"][b,:,2]
        packet=d["packets"][b] if m=="preview60" else None
        obs=[]
        for c,l in zip(centers,locks):
            feat=feature(c,l,arr,yaw,packet)
            cut=arr<=l+1e-12
            np.testing.assert_array_equal(feat,feature(c,l,arr[cut],yaw[cut],packet))
            obs.append(feat)
        out.append(obs)
    return np.array(out)


def locks_for(c):
    return np.floor((c-.020)*200+1e-8)/200.


def fit(specs):
    xs={m:[] for m in METHODS[1:]};ys=[]
    for spec in specs:
        d=load(spec,True)
        c=d["event"]+np.arange(-24,81)*.005
        l=locks_for(c);s=baseline(d,c,l)
        gold=true_tracks(d,c,OFFSETS)
        dy=(gold[1]-s[1])-(gold[0]-s[0])
        ys.append(dy.reshape(len(c),-1))
        for m in xs:
            x=yaw_curves(d,c,l,m)
            xs[m].append(x[1]-x[0])
    y=np.concatenate(ys);out={}
    for m,v in xs.items():
        X=np.concatenate(v)
        scale=np.sqrt(np.mean(X*X,axis=0)).clip(1e-6)
        scaled=X/scale;w=np.linalg.solve(scaled.T@scaled+len(X)*.03*np.eye(X.shape[1]),scaled.T@y)
        out[m]=dict(scale=scale,weights=w)
        np.savez(ROOT/f"head-{m}.npz",**out[m])
    return out


def interpolate(track,offset):
    return np.stack([np.stack([np.stack([np.interp(offset,OFFSETS,col) for col in row.T],axis=1)
                                               for row in branch]) for branch in track])


def packets(d):
    t=d["time_s"];event=d["event"]
    signed={k:d[k][1]-d[k][0] for k in ("joints","imu","contacts_n")}
    near={"imu":(np.linalg.norm(signed["imu"][:,:3],axis=1)>=.02)|(np.linalg.norm(signed["imu"][:,3:],axis=1)>=.2),
          "joints":(np.max(np.abs(signed["joints"][:,:12]),axis=1)>=.005)|(np.max(np.abs(signed["joints"][:,12:]),axis=1)>=.05),
          "contacts_n":np.max(np.abs(signed["contacts_n"]),axis=1)>=5}
    def first(mask,clock):
        i=np.flatnonzero(mask);return float(clock[i[0]]) if len(i) else None
    out={}
    for k,hz,delay in (("imu",10,.020),("joints",50,.020),("contacts_n",100,.005)):
        idx=np.arange(0,len(t),200//hz)
        out[k]={}
        for name,val in (("exact",np.any(signed[k]!=0,axis=1)),("threshold",near[k])):
            ix=first(val[idx] & (t[idx]>=event-1e-9),t[idx])
            out[k][name]=None if ix is None else ix+delay
    for typ in ("exact","threshold"):
        out.setdefault("strong",{})[typ]=min(out[k][typ] for k in ("imu","joints","contacts_n") if out[k][typ] is not None)
    pos=np.linalg.norm(d["camera_position_m"][1]-d["camera_position_m"][0],axis=1)
    rot0,rot1=[Rotation.from_quat(q[:,[1,2,3,0]]) for q in d["camera_orientation_wxyz"]]
    degrees=np.degrees((rot0.inv()*rot1).magnitude())
    for signal,values,lev in (("translation",pos,.001),("rotation",degrees,.1)):
        hit=values>=lev
        out[signal]=dict(exact=first(values>1e-12,t),confirmed_threshold=first(hit & np.r_[False,hit[:-1]],t))
    return out


def evaluate(spec,heads):
    d=load(spec,False);e=d["event"]
    first=np.ceil(e*30-.5-1e-9)
    c=(first+.5+np.arange(-2,12))/30.
    l=locks_for(c);events=packets(d)
    s=baseline(d,c,l);pred={"S":s}
    for m in METHODS[1:]:
        x=yaw_curves(d,c,l,m)
        corr=((x/heads[m]["scale"])@heads[m]["weights"]).reshape(*s.shape)
        pred[m]=s+corr
    for j,lock in enumerate(l):
        if lock+1e-10<events["strong"]["exact"]:
            np.testing.assert_array_equal(s[0,j],s[1,j])
    ix=d["first_cmd_ix"];announce=float(d["body_command_available_s"][ix]);used=float(d["body_command_policy_use_s"][ix])
    out=dict(seed=spec["seed"],surface=spec["surface"],sha256=d["source_sha256"],event=e,arrival=announce,motor=used,
             actual_issue_to_execution_ms=1000*(used-announce),packet_and_motion_times_s=events,frames={})
    for ms in (8,2):
        off=np.linspace(-ms/2000.,ms/2000.,5)
        gold=true_tracks(d,c,off)
        pixels=np.stack([projected_pixels(tr,1.) for tr in gold])
        delta=np.sqrt(np.mean(np.sum((pixels[1]-pixels[0])**2,axis=-1),axis=(1,2)))
        pairerrs={};brancherrs={};yawerrs={}
        for m in METHODS:
            track=interpolate(pred[m],off)
            estimate=np.stack([projected_pixels(tr,1.) for tr in track])
            sq=np.sum((estimate-pixels)**2,axis=-1)
            brancherrs[m]=np.sqrt(sq.mean(axis=(2,3)))
            pairerrs[m]=np.sqrt(sq.mean(axis=(0,2,3)))
            dd=(estimate[1]-estimate[0])-(pixels[1]-pixels[0])
            yawerrs[m]=np.sqrt(np.mean(np.sum(dd**2,axis=-1),axis=(1,2)))
        frames=[]
        for j,(center,lock,D) in enumerate(zip(c,l,delta)):
            info={}
            for method,tmsg in (("issued",announce),("preview60",e-.060)):
                for source in ("strong","imu"):
                    for typ in ("exact","threshold"):
                        sen=events[source][typ]
                        for clock,when in (("lock",lock),("open",center-ms/2000.),("ready",center+ms/2000.)):
                            info["_".join((method,source,typ,clock))]=bool(tmsg<=when+1e-10 and sen-when>=.005-1e-10)
            frames.append(dict(relative_index=j-2,center_s=float(center),lock_s=float(lock),open_s=float(center-ms/2000.),
                pair_projection_difference_px192=float(D),oracle_branch_ambiguity_rms=D/2,info=info,
                errors_px192={m:float(pairerrs[m][j]) for m in METHODS},
                errors_by_branch_px192={m:brancherrs[m][:,j].tolist() for m in METHODS},
                difference_prediction_error_px192={m:float(yawerrs[m][j]) for m in METHODS},
                before_observable_position_threshold=bool(lock<events["translation"]["confirmed_threshold"]),
                before_observable_angle_threshold=bool(lock<events["rotation"]["confirmed_threshold"]),
                preview_received_but_not_yet_executed=e-.060-1e-10<=lock<e-1e-10))
        out["frames"][str(ms)]=frames
    return out


def summarize(rows,ms,method,source,typ,stage):
    key="_".join((method,source,typ,stage))
    all_frames=[f for r in rows for f in r["frames"][str(ms)] if f["relative_index"]>=0]
    opportunity=[f for f in all_frames if f["info"][key]]
    good=[f for f in opportunity if f["oracle_branch_ambiguity_rms"]>=.1]
    gain=lambda f:f["errors_px192"]["S"]-f["errors_px192"][method]
    by={r["seed"]:[f for f in r["frames"][str(ms)] if f["relative_index"]>=0 and f["info"][key] and f["oracle_branch_ambiguity_rms"]>=.1] for r in rows}
    per_route=[np.mean([gain(f) for f in r["frames"][str(ms)] if f["relative_index"]>=0]) for r in rows]
    return dict(assigned_frames=len(all_frames),message_known_while_sensor_differs_later=len(opportunity),
        oracle_half_D_max_under_info=max((f["oracle_branch_ambiguity_rms"] for f in opportunity),default=None),
        old_contrast_D_ge_010_inside_info=sum(f["pair_projection_difference_px192"]>=.1 for f in opportunity),
        informative_frames=len(good),informative_routes=sum(bool(x) for x in by.values()),
        full_route_mean_S_RMS_px=float(np.mean([f["errors_px192"]["S"] for f in all_frames])),
        full_route_mean_candidate_RMS_px=float(np.mean([f["errors_px192"][method] for f in all_frames])),
        ave_full_route_gain_px=float(np.mean(per_route)),routes_with_positive_gain=int(np.sum(np.array(per_route)>0)),
        selected_route_mean_gain_px=float(np.mean([np.mean([gain(f) for f in x]) for x in by.values() if x])) if good else None,
        best_theoretical_ambiguity_RMS_on_all_assigned=float(np.sqrt(np.sum([f["oracle_branch_ambiguity_rms"]**2 for f in opportunity])/len(all_frames))),
        qualifies=bool(sum(bool(x) for x in by.values())>=6 and np.mean(per_route)>=.020 and good and np.mean([np.mean([gain(f) for f in x]) for x in by.values() if x])>0))


def main():
    train=[s for s in read(TRAIN/"design.json")["pairs"] if s["maneuver"]=="turn"]
    held=[s for s in read(TEST/"fork_confirmation_design.json")["pairs"] if s["maneuver"]=="turn"]
    assert len(train)==2 and len(held)==12
    heads=fit(train)
    rows=[evaluate(s,heads) for s in held]
    agg={f"{ms}-{m}-{sensor}-{typ}-{clock}":summarize(rows,ms,m,sensor,typ,clock)
         for ms in (8,2) for m in METHODS[1:] for sensor in ("strong","imu") for typ in ("exact","threshold") for clock in ("lock","open","ready")}
    eps={}
    for ms in (8,2):
        before=[f for r in rows for f in r["frames"][str(ms)] if f["preview_received_but_not_yet_executed"]]
        eps[str(ms)]=dict(frames=len(before),max_future_oracle_half_D=max(f["oracle_branch_ambiguity_rms"] for f in before),
            max_gain_before_execution=max(f["errors_px192"]["S"]-f["errors_px192"]["preview60"] for f in before),
            mean_gain_before_execution=float(np.mean([f["errors_px192"]["S"]-f["errors_px192"]["preview60"] for f in before])))
    write(ROOT/"summary.json",dict(train_ids=[s["seed"] for s in train],evaluation_ids=[s["seed"] for s in held],by_condition=agg,
        before_execution=eps,measured_advance_20ms_routes=sum(r["actual_issue_to_execution_ms"]>=20-1e-8 for r in rows),
        native_mechanism_gate=agg["8-issued-strong-exact-lock"]["qualifies"],
        simulation_preview_gate=agg["8-preview60-strong-exact-lock"]["qualifies"],
        positive_original_preintent_established=False,model_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("head-*.npz")}))
    write(ROOT/"per-route.json",rows)
    print({k:agg[k] for k in ("8-issued-strong-exact-lock","8-preview60-strong-exact-lock","8-preview60-imu-threshold-lock")},flush=True)


if __name__=="__main__":
    main()
