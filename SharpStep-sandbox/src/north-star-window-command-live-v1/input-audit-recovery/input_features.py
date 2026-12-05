"""Independent pre-exposure ridge features from measured clocks and the emitted actuator stream."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
BASE=RUNS/"north-star-window-live-v1"
STAND=RUNS.parent
TRAIN=RUNS/"go2-gs-corpus-v1"
WEIGHT=RUNS/"north-star-sustained-command-only-v1"
ABS=RUNS/"north-star-absolute-shutter-dev-v1"
LAGS={"imu":(0,.05,.10,.20),"stance":(0,.02,.04,.08,.12),"joint":(0,.02,.04,.08,.12),
      "cmd":(0,.04,.10,.20),"target":(0,.02,.04,.08,.12)}
MODES={"S":("imu","stance","joint"),"B":("cmd",),"A":("cmd","target"),"C":tuple(LAGS)}
MODAL={"S":"S","P":"S","B":"B","BP":"B","AP":"A","FP":"C"}
PREVIEW={"P","BP","AP","FP"}
OFF=np.array([-.01,-.005,0,.005,.01])
sys.path[:0]=[str(STAND/"control_gs"),str(STAND)]
from photon_restore import filter_rgb
import cv2

def read(path):
    return json.loads(path.read_text())

def fp(arr):
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()

def file_sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def loadweights(mode,post):
    real=mode!="S" or post
    path=(WEIGHT/("forty-"+mode+".npz")) if real else RUNS/"north-star-motion-dev-v1/model-preopen-S_joint.npz"
    with np.load(path) as z:return tuple(z[k] for k in ("mean","scale","weights","intercept"))

@lru_cache
def weights(mode,post):
    return loadweights(mode,post)

def streams(t,imu,joints,stance,cb,body,cj,target):
    return {key:(np.asarray(times),np.asarray(times)+delay,np.asarray(values,dtype="f4")) for key,times,delay,values in
            (("imu",t[::20],.020,imu[::20]),("stance",t[::2],.005,stance[::2]),("joint",t[::4],.020,joints[::4]),
             ("cmd",cb,0,body),("target",cj,0,target))}
def predict(ch,mode,lock,strict,post=False):
    picks={}
    for k in MODES[mode]:
        measured,avail,data=ch[k]
        query=lock-np.asarray(LAGS[k])
        sel=np.searchsorted(avail,query+1e-12,side="right")-1
        if strict and k in ("cmd","target"):
            sel=np.minimum(sel,np.searchsorted(measured,lock-1e-10)-1)
        if np.any(sel<0):return np.zeros((5,6),np.float32),False
        picks[k]=(data[sel],query-measured[sel])
    parts=[]
    if mode in ("B","A"):
        for v,a in picks.values():parts.extend((v.ravel(),a,np.diff(v,axis=0).ravel()))
        prior=0.
    else:
        imu,ia=picks["imu"];stance,sa=picks["stance"];joint,ja=picks["joint"]
        v=stance.clip(0,200);q=joint[:,:12]
        parts=[imu.ravel(),ia,v.ravel(),sa,np.diff(v,axis=0).ravel(),joint.ravel(),ja,np.diff(q,axis=0).ravel()]
        prior=np.zeros((5,6));prior[:,3:]=OFF[:,None]*imu[0,:3]
        if mode=="C":
            cmd,ca=picks["cmd"];target,ta=picks["target"]
            parts.extend((cmd.ravel(),ca,target.ravel(),ta,np.diff(target,axis=0).ravel(),
                          np.diff(cmd,axis=0).ravel(),(target-q).ravel()))
    mean,scale,w,b=weights(mode,post)
    coeff=(np.concatenate(parts)-mean)/scale
    result=np.einsum("i,ij->j",coeff,w,optimize=False)+b
    return (result.reshape(5,6)+prior).astype(np.float32),True

def train():
    import importlib.util
    sp=importlib.util.spec_from_file_location("common_archived_window_audit",BASE/"independent_audit.py")
    mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
    old=read(ROOT/"thresholds.json")
    gold={(r['clip'],r['frame']):r for r in old['rows']}
    source=[];provided=[];delta_ready=0
    ids={m:[] for m in MODES}
    strict={m:[] for m in MODES}
    for p in sorted((ABS/"train-pairs").glob("*.json")):
        with np.load(TRAIN/"motion"/(p.stem+".npz")) as z:
            cb=z["body_command_available_s"];cj=z["joint_target_available_s"]
            assert np.array_equal(cj,z["joint_target_issued_s"]) and np.array_equal(cb,z["body_command_issued_s"])
            # Training includes the pre-zero target. Verify mapping to post-write actual target on the covered interior.
            mapped=(cj>=0)&(cj+.005<=z['time_s'][-1]+1e-10)
            native=np.searchsorted(z['time_s'],cj[mapped]+.005-1e-9)
            np.testing.assert_allclose(z['joint_target_issued_rad'][mapped],z['joint_target_rad'][native],atol=2e-7,rtol=0)
            ch=streams(z['time_s'],z['imu'],z['joints'],z['contacts_n'],cb,z['body_command_m_s_rad_s'],cj,z['joint_target_issued_rad'])
        for row in read(p):
            i=row["frame"];c=(i+.5)/30;lock=np.floor((c-.020)*200+1e-8)/200
            source.append([row["psnr"]["2"],row["psnr"]["8"]])
            provided.append((p.stem,i))
            delta_ready+=int(np.any(abs(cb-lock)<1e-9))
            for name in MODES:
                a,ok=predict(ch,name,lock,False);b,ok2=predict(ch,name,lock,True);assert ok and ok2
                scored=mod.proxy(a); strict[name].append(mod.proxy(b)); ids[name].append(scored)
                expect=row["score"] if name=="S" else gold[p.stem,i]["scores"][name]
                assert abs(scored-expect)<1e-7,(p.stem,i,name,scored,expect)
    yy=np.asarray(source)
    def select(v):
        v=np.asarray(v);cuts=np.unique(v)
        cand=np.r_[np.nextafter(cuts[0],-np.inf),(cuts[1:]+cuts[:-1])/2,np.nextafter(cuts[-1],np.inf)]
        m=np.array([np.where(v>=k,yy[:,0],yy[:,1]).mean() for k in cand])
        j=np.flatnonzero(np.isclose(m,m.max(),atol=1e-12,rtol=0))[-1]
        return float(cand[j]),float(m[j]),int((v>=cand[j]).sum())
    out={}
    for name in MODES:
        measured,db,n=select(ids[name])
        exp=old["heads"][name]["threshold"] if name!="S" else read(ABS/"threshold.json")["threshold_px"]
        np.testing.assert_allclose(measured,exp,atol=1e-7,rtol=0)
        s,d,ns=select(strict[name]);a=np.array(ids[name]);b=np.array(strict[name])
        out[name]=dict(published_threshold=exp,reconstructed_threshold=measured,mean_train_db=db,short=n,
            strict_order_training_cut=s,strict_order_mean_train_db=d,strict_order_selected=ns,
            same_tick_changed_scores=int((abs(a-b)>1e-7).sum()),changed_shutters_at_original_threshold=int(((a>=exp)!=(b>=exp)).sum()),
            max_score_discrepancy_px=float(np.max(abs(a-b))),
            weight=file_sha(WEIGHT/("forty-"+name+".npz")))
    assert len(provided)==len(set(provided))==160 and len({k for k,_ in provided})==40
    return dict(centers=160,routes=40,locks_coincident_with_motor_issue=delta_ready,thresholds=out)
