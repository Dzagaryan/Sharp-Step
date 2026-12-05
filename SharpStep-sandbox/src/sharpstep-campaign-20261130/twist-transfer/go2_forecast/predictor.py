from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parent
HORIZONS_S=np.array([.020,.055,.100,.160])
OFFSET_M=np.array([.15,0.,.15])

def _received_samples(stream,query,width):
    measured=np.asarray(stream["measured_s"],dtype=float)
    received=np.asarray(stream["received_s"],dtype=float)
    value=np.asarray(stream["values"])
    if measured.ndim!=1 or received.shape!=measured.shape or value.shape!=(len(received),width):
        raise ValueError("Inconsistent timestamp and channel shapes")
    if len(measured)==0 or not np.isfinite(measured).all() or not np.isfinite(received).all() or (received<measured-1e-8).any():
        raise ValueError("A received observation needs finite measurement and receipt times in the same clock")
    rows=[];ages=[]
    for t in query:
        eligible=np.flatnonzero((received<=t+1e-9)&(measured<=t+1e-9))
        if not len(eligible):
            raise ValueError("Incomplete received history before a required sample")
        j=eligible[np.argmax(measured[eligible])]
        rows.append(value[j]);ages.append(t-measured[j])
    r=np.asarray(rows,dtype="f4")
    if not np.isfinite(r).all():
        raise ValueError("Sensor history contains a nonfinite observation")
    return r,np.array(ages)

def sample_history(cut_s,streams):
    if not np.isfinite(cut_s):
        raise ValueError("Expected a finite cutoff timestamp")
    query=cut_s+np.arange(-20,1)*.010
    rows=[];ages={}
    for name,width in (("imu",6),("joints",24),("feet",4),("last_targets",12),("current_twist",3)):
        v,age=_received_samples(streams[name],query,width)
        rows.append(v.clip(0,200) if name=="feet" else v);ages[name]=age
    return np.concatenate(rows,axis=1),ages

class Predictor:
    def __init__(self):
        self.temporal=torch.jit.load(str(ROOT/"temporal.pt"),map_location="cpu").eval()
        with np.load(ROOT/"parameters.npz") as z:
            self.spec={k:z[k].copy() for k in z}

    @torch.inference_mode()
    def predict(self,history,cut_s,packet=None,*,execution_probability=1.0):
        probability=float(execution_probability)
        if not np.isfinite(probability) or not 0.<=probability<=1.:
            raise ValueError("Execution probability must be between zero and one")
        x=np.asarray(history,dtype="f4")
        if x.shape!=(21,49) or not np.isfinite(x).all() or not np.isfinite(cut_s):
            raise ValueError("Expected 21 ordered samples by 49 channels and a finite cutoff")
        p=self.spec
        current=x[-1,-3:]
        omega=x[-1,:3];rv=omega[None]*HORIZONS_S[:,None]
        v=np.r_[current[:2],0.]
        translation=HORIZONS_S[:,None]*v+Rotation.from_rotvec(rv).apply(OFFSET_M)-OFFSET_M
        prior=np.concatenate((translation,rv),axis=1).astype("f4")
        normalized=torch.from_numpy(((x-p["off"])/p["sd"])[None])
        result=prior+self.temporal(normalized)[0].numpy()*p["ys"]+p["yo"]
        if packet is None:
            return result
        times=np.asarray([packet[k] for k in ("issued_s","received_s","apply_s","end_s")],dtype=float)
        if not np.isfinite(times).all() or times[1]<times[0]-1e-9:
            raise ValueError("Invalid motor packet timestamps")
        if times[1]>cut_s+1e-9 or probability==0.:
            return result
        if abs(times[2]-cut_s-.020)>1e-6 or times[3]<cut_s+.160-1e-9:
            raise ValueError("Model calibrated for application in 20 ms, maintained through the 160 ms horizon")
        target=np.asarray(packet["twist"],dtype=float)
        if target.shape!=(3,) or not np.isfinite(target).all():
            raise ValueError("Expected forward m/s, left m/s and yaw rad/s")
        descriptor=np.r_[x[-1,:3],x[-1,:3]-x[-6,:3],x[-1,30:34]/100,x[-1,-3:]]
        slopes=p["bm"]+np.tensordot((descriptor-p["zm"])/p["zs"],p["bw"],axes=(0,0))
        return result+probability*np.tensordot(target-current,slopes,axes=(0,0))
