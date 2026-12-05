from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"physical-twist-forecast"))
import signals
def choose(rows,dist,angle):
    eligible=[r for r in rows if r["translation_mm"]<=dist and r["stim_deg"]<=angle]
    used=set();selected=[]
    for r in sorted(eligible,key=lambda v:(v["translation_mm"]/dist+v["stim_deg"]/angle,v["target"])):
        block=set(range(r["target"]-3,r["target"]+7))
        if not block&used:
            selected.append(r["target"]);used|=block
    return dict(candidates=len(eligible),independent=sorted(selected))
def one(tag):
    root=signals.C/"grandtour-exposure"/tag
    ca,cam=signals.read_tar(root,"hdr_front",["timestamp","sequence_id"])
    _,state=signals.read_tar(root,"anymal_state_state_estimator",["timestamp","pose_orien","pose_pos"])
    _,stim=signals.read_tar(root,"stim320_imu",["timestamp","ang_vel"])
    t0=cam["timestamp"][0];ts=cam["timestamp"]-t0
    mask=(state["timestamp"]-t0>=ts[99]-.1)&(state["timestamp"]-t0<=ts[700]+.1)
    t=state["timestamp"][mask]-t0;rs=R.from_quat(state["pose_orien"][mask])
    lever=np.load(BASE/"physical-twist-forecast/derived"/tag/"g5.npz")["lever"]
    pos=state["pose_pos"][mask]+rs.apply(lever)
    mask=(stim["timestamp"]-t0>=ts[99]-.1)&(stim["timestamp"]-t0<=ts[700]+.1)
    st=stim["timestamp"][mask]-t0;w=stim["ang_vel"][mask]
    step=R.from_rotvec(w[:-1]*np.diff(st)[:,None]).as_matrix()
    att=np.empty((len(st),3,3));att[0]=np.eye(3)
    for i,a in enumerate(step):
        att[i+1]=att[i]@a
    ori=R.from_matrix(att);rows=[];invalid=0
    for target in range(103,695):
        tt=ts[target:target+7]
        if (np.diff(cam["sequence_id"][target-3:target+7])!=1).any() or np.max(abs(np.diff(tt)-.1))>.002:
            invalid+=1;continue
        lo,hi=np.searchsorted(t,tt[[0,-1]],"left");sl,sh=np.searchsorted(st,tt[[0,-1]],"left")
        if lo<1 or sl<1 or hi>=len(t) or sh>=len(st) or np.max(np.diff(t[lo-1:hi+1]))>.025 or np.max(np.diff(st[sl-1:sh+1]))>.009:
            invalid+=1;continue
        d=np.linalg.norm(pos[lo-1:hi+1]-pos[lo],axis=1)
        angle=lambda q,i,j:float(np.rad2deg((q[i].inv()*q[i-1:j+1]).magnitude().max()))
        rows.append(dict(target=target,translation_mm=float(d.max()*1000),stim_deg=angle(ori,sl,sh),tsif_deg=angle(rs,lo,hi)))
    res=dict(tag=tag,candidates=len(rows),invalid=invalid,strict=choose(rows,2.,.065),loose=choose(rows,6.,.2),
        min_translation_mm=min(r["translation_mm"] for r in rows),min_stim_deg=min(r["stim_deg"] for r in rows),rows=rows)
    d=HERE/"eligibility";d.mkdir(exist_ok=True);(d/(tag+".json")).write_text(json.dumps(res,allow_nan=False)+"\n")
    print(tag,res["strict"],res["loose"],flush=True)
if __name__=="__main__":
    tags=sorted(p.parent.name for p in (signals.C/"grandtour-exposure").glob("*/hdr_frames.tar"))
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(one,tags))
