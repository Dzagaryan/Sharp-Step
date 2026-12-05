"""Replay eight pre-registered optical heads on identical command-driven native motions."""
import bisect
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.sched_setaffinity(0,{24,25})
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
SRC=BASE/"north-star-sustained-live-v1"
FACTOR=BASE/"north-star-sustained-factorial-v1"
sys.path[:0]=[str(FACTOR),str(BASE.parent/"control_gs"),str(BASE/"north-star-motion-dev-v1")]
from replay import EVAL, Optics, Windows, make_maps
from photon_servo import PhotonServo
from render import Renderer
from score_sustained import quality
from servo_motion import LAGS, PacketHistory, ServoMotion
from evaluate import errors, truth
cv2.setNumThreads(1)
CLOCK=time.perf_counter_ns
FAMILIES=("six","forty")
MODES=("B","A","S","C")
IDS=[(f,m) for f in FAMILIES for m in MODES]


def read(path):
    return json.loads(path.read_text())


def store(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda v:v.item())+"\n")
    tmp.replace(path)


def sha(rgb):
    return hashlib.sha256(rgb).hexdigest()


class CommandOnly:
    """The only mutable inputs are issued events. There is no telemetry callback."""
    def __init__(self,mode,params):
        self.history={"cmd":PacketHistory(0.)}
        if mode=="A":
            self.history["target"]=PacketHistory(0.)
        self.params=params
        self.last_valid=False

    def body(self,t,command):
        self.history["cmd"].add(t,command)

    def targets(self,t,joint_targets):
        self.history["target"].add(t,joint_targets)

    def predict(self,center,cutoff):
        self.last_valid=all(channel.arrivals and channel.arrivals[0]+LAGS[name][-1]<=cutoff+1e-12
                            for name,channel in self.history.items())
        if not self.last_valid:
            return np.zeros((5,6),dtype="f4")
        blocks=[]
        for name,channel in self.history.items():
            values,age=channel.get(cutoff,LAGS[name])
            blocks.extend((values.ravel(),age,np.diff(values,axis=0).ravel()))
        mean,scale,weights,bias=self.params
        return (np.einsum("i,ij->j",(np.concatenate(blocks)-mean)/scale,weights,optimize=False)+bias).reshape(5,6).astype("f4")


def latest(channels,lock):
    arrivals=[]
    for channel in channels:
        i=bisect.bisect_right(channel.arrivals,lock+1e-12)-1
        if i<0:
            return None
        arrivals.append(channel.arrivals[i])
    return max(arrivals)


def prediction(head,mode,center,cutoff):
    if mode in ("B","A"):
        return head.predict(center,cutoff)
    return head.predict(center,cutoff,mode=mode+"_joint")


def scheduler(photon,pose,valid):
    if not valid:
        return 8
    a,b=photon.pixel_positions(photon.decoder.points[::36,::48],photon.endpoints(pose,8))
    return 2 if np.quantile(np.linalg.norm(a-b,axis=-1),.75)>=1.5 else 8


def build(family,mode):
    with np.load(ROOT/f"{family}-{mode}.npz") as stored:
        params=tuple(stored[k] for k in ("mean","scale","weights","intercept"))
    if mode in ("B","A"):
        return CommandOnly(mode,params)
    head=ServoMotion()
    head.models["open",mode+"_joint"]=params
    return head


def prefix_evidence(head,mode,lock):
    if mode in ("B","A"):
        return latest(head.history.values(),lock)
    keys=("imu","stance","joint") if mode=="S" else tuple(LAGS)
    return latest([head.channels[k] for k in keys],lock)


def summarize_clock(rows):
    records={}
    for k in ("choice_ms","pose_prediction_ms","maps_own_ms","maps_common_ms","preparation_own_ms","preparation_common_ms",
              "headroom_before_open_own_ms","latest_packet_before_lock_ms","post_own_ms","post_common_ms"):
        arr=[v[k] for v in rows if v.get(k) is not None]
        records[k]=dict(count=len(arr),minimum=float(np.min(arr)),median=float(np.median(arr)),p95=float(np.percentile(arr,95)),maximum=float(np.max(arr)))
    full=[r for r in rows if r["history_valid"]]
    return dict(metrics=records, valid=len(full),first_valid_frame=full[0]["i"],first_valid_lock_s=full[0]["lock_s"],
                host_preparation_fitted_before_nominal_open=sum(r["headroom_before_open_own_ms"]>=0 for r in rows))


def measure(case_id):
    case=SRC/"cases"/f"{case_id}-motion_c-photon_c"
    vision=case/"vision"
    stage=read(vision/"photon-stages.json")
    log=read(vision/"controller.json")
    seed=log["seed"]
    n=log["frame_count"]
    with np.load(vision/"frames.npz") as z:
        origin,rot=z["origin"],z["rotation"]
    with np.load(vision/"photon-rgb.npz") as z:
        raw=z["noisy_rgb"]
    # Evaluator and the S/C harness read sensors; CommandOnly only accepts published commands.
    with np.load(case/"physics/trajectory.npz") as z:
        time_s=z["time_s"]
        xyz,quat=z["camera_position_m"][0],z["camera_orientation_wxyz"][0]
        imu,qdq,force=z["imu"][0],z["joints"][0],z["contacts_n"][0]
        body,target=z["body_command_m_s_rad_s"][0],z["joint_target_issued_rad"][0]
        cmdtimes=z["body_command_policy_use_s"]
        for name in ("body_command_issued_s","body_command_available_s","joint_target_issued_s","joint_target_available_s"):
            np.testing.assert_array_equal(cmdtimes,z[name])
        command={round(t*200):k for k,t in enumerate(cmdtimes) if t>=-1e-9}
        centers=(np.arange(n)+.5)/30.
        gold=truth(z,0,centers)
    heads={x:build(*x) for x in IDS}
    records={x:[] for x in IDS}
    poses={x:[] for x in IDS}
    optics=Optics(Renderer.from_pose(origin[0],rot[0],seed,True),time_s,xyz,quat,seed)
    qa=[]
    for ms in (2,8):
        at=[i for i,v in enumerate(stage["frames"]) if v["exposure_ms"]==ms]
        for i in [at[0],at[-1]]:
            linear,noisy=optics.acquire(i,ms)
            assert linear==stage["frames"][i]["integrated_rgb_sha256"] and sha(noisy)==stage["frames"][i]["noisy_rgb_sha256"]
            qa.append(i)
    imgs={f+"_"+m+"_"+variant:Windows() for f,m in IDS for variant in ("common","own")}
    alt_shas={}
    with tempfile.TemporaryDirectory(prefix="issued-replay-") as tmp:
        photon=PhotonServo(tmp,seed,"sensor",n,capture="fixed8",restoration="photon_c",light=1000)
        phase=0
        for j,t in enumerate(time_s):
            for family,mode in IDS:
                if mode in ("C","S"):
                    heads[family,mode].telemetry(t,imu[j,:3],imu[j,3:],qdq[j,:12],qdq[j,12:],force[j])
            i=phase
            if i<n:
                center=centers[i]
                lock=np.floor((center-.020)*200+1e-8)/200.
                if t>=lock-1e-8:
                    assert abs(t-stage["preparation"][str(i)]["called_on_tick"])<1e-10
                    actual=stage["frames"][i]["exposure_ms"]
                    for f,m in IDS[i%len(IDS):]+IDS[:i%len(IDS)]:
                        head=heads[f,m]
                        begin=CLOCK()
                        p=prediction(head,m,center,lock)
                        ms=scheduler(photon,p,head.last_valid)
                        split=CLOCK()
                        # The deployed active pipeline queries camera choice and restoration head separately.
                        pose=prediction(head,m,center,lock)
                        end=CLOCK()
                        valid=bool(head.last_valid)
                        info=prefix_evidence(head,m,lock) if valid else None
                        assert info is None or info<=lock+1e-10
                        if f=="six" and m=="C":
                            assert ms==actual,(i,ms,actual)
                        poses[f,m].append(pose)
                        records[f,m].append(dict(i=i,lock_s=float(lock),dispatch_tick_s=float(t),
                            exposure_ms=ms,common_ms=actual,history_valid=valid,latest_required_packet_s=info,
                            latest_packet_before_lock_ms=(1000*(lock-info) if info is not None else None),
                            choice_ms=(split-begin)/1e6,pose_prediction_ms=(end-split)/1e6))
                    phase+=1
            if j in command:
                k=command[j]
                for f,m in IDS:
                    head=heads[f,m]
                    if m in ("A","B"):
                        head.body(t,body[k])
                        if m=="A":
                            head.targets(t,target[k])
                    elif m=="C":
                        head.issued(t,body[k],target[k])
        assert phase==n
        for i,center in enumerate(centers):
            actual=stage["frames"][i]["exposure_ms"]
            assert sha(raw[i])==stage["frames"][i]["noisy_rgb_sha256"]
            alternate=None
            if i in EVAL and any(records[x][i]["exposure_ms"]!=actual for x in IDS):
                linear,alternate=optics.acquire(i,10-actual)
                alt_shas[i]=dict(exposure_ms=10-actual,linear=linear,noisy=sha(alternate))
            for f,m in IDS[i%len(IDS):]+IDS[:i%len(IDS)]:
                tag=(f,m)
                pose=poses[tag][i]
                row=records[tag][i]
                own=row["exposure_ms"]
                latest_start=row["dispatch_tick_s"]
                for ms in sorted({actual,own}):
                    t0=CLOCK();maps=make_maps(photon,pose,ms);t1=CLOCK()
                    if ms==actual:
                        row["maps_common_ms"]=(t1-t0)/1e6
                    if ms==own:
                        row["maps_own_ms"]=(t1-t0)/1e6
                    # Check all historical C/C frames even outside the scoring windows.
                    if i not in EVAL and (f,m)!=("six","C"):
                        continue
                    shot=raw[i] if ms==actual else alternate
                    assert shot is not None
                    photon.maps[i]=maps
                    photon.plan[i]={"exposure_ms":ms}
                    t0=CLOCK();rgb=photon.restored_image({"index":i,"raw":shot},None);t1=CLOCK()
                    if (f,m)==("six","C"):
                        assert sha(rgb)==stage["frames"][i]["enhanced_rgb_sha256"]
                    if i in EVAL:
                        if ms==actual:
                            imgs[f+"_"+m+"_common"].frames[i]=rgb
                            row["post_common_ms"]=(t1-t0)/1e6
                        if ms==own:
                            imgs[f+"_"+m+"_own"].frames[i]=rgb
                            row["post_own_ms"]=(t1-t0)/1e6
                for suffix in ("own","common"):
                    row["preparation_"+suffix+"_ms"]=row["choice_ms"]+row["pose_prediction_ms"]+row["maps_"+suffix+"_ms"]
                row["headroom_before_open_own_ms"]=1000*(center-own/2000.-latest_start)-row["preparation_own_ms"]
                del maps
    optics.noise.close()
    print(case_id,"rendered",len(alt_shas),"changed window frames",flush=True)
    scored=quality(origin,rot,log["scene"],seed,imgs)
    existing=read(FACTOR/f"{case_id}.json")["scores"]["methods"]
    for label,baseline in (("six_C_common","CC"),("six_C_own","CC"),("six_S_common","CS"),("six_S_own","SS")):
        assert scored["methods"][label]==existing[baseline],(label,scored["methods"][label],existing[baseline])
    geo={}
    for x in IDS:
        e=errors(np.stack(poses[x]),gold)
        geo["_".join(x)]=dict(projection_rmse_px_native_at_1m=2*e["proj_rmse_px_1.0m"],z_rmse_mm=e["z_rmse_mm"],
                               roll_rmse_deg=e["roll_rmse_deg"],pitch_rmse_deg=e["pitch_rmse_deg"])
    results=dict(clip=case_id,seed=seed,methods=scored["methods"],windows=scored["windows"],
        invalid_depth_frames=scored["invalid_depth_frames"],geometric_errors=geo,
        clocks={"_".join(k):summarize_clock(v) for k,v in records.items()},
        per_frame_records={"_".join(k):v for k,v in records.items()},
        actual_rgb_reference_hashes_confirmed=n, optical_qa_frames=qa, alternative_noisy_sha256=alt_shas,
        choices={ "_".join(k):dict(gs2=sum(r["exposure_ms"]==2 for r in v),gs8=sum(r["exposure_ms"]==8 for r in v),
                                   mismatched_actual=sum(r["exposure_ms"]!=r["common_ms"] for r in v),
                                   mismatched_scored=sum(r["exposure_ms"]!=r["common_ms"] for r in v if r["i"] in EVAL)) for k,v in records.items()})
    store(ROOT/f"{case_id}.json",results)
    print(case_id,"scored",flush=True)


if __name__=="__main__":
    for clip in read(SRC/"design.json")["clips"]:
        measure(clip["clip_id"])
