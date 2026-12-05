"""Use only native callback deliveries, including physical motor application order within a tick."""
from bisect import bisect_right
from pathlib import Path
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
CHANNELS={"S":("imu","joints","feet"),"F":("imu","joints","feet","B","J")}
WIDTHS={"imu":6,"joints":24,"feet":4,"B":3,"J":12}
class CausalRidge:
    def __init__(self,arm):
        self.arm=arm;self.channels=CHANNELS[arm]
        self.t={n:[] for n in self.channels};self.host={n:[] for n in self.channels};self.rows={n:[] for n in self.channels}
        with np.load(ROOT.parent/"north-star-variable-light-command-optics-v1/weights.npz") as w:
            self.mean,self.scale,self.coef,self.mu=[w[f"{arm}_{i}"] for i in range(4)]
    def add(self,t,payload):
        copies={n:np.asarray(v,dtype="f4").copy() for n,v in payload.items()}
        received=time.monotonic()
        for n,v in copies.items():
            assert v.shape==(WIDTHS[n],)
            self.t[n].append(t);self.host[n].append(received);self.rows[n].append(v)
    def sensor(self,t,gyro,acc,q,dq,feet):
        self.add(t,dict(imu=np.concatenate((gyro,acc)),joints=np.concatenate((q,dq)),feet=feet))
    def motor(self,t,body,target):
        if self.arm=="F":self.add(t,dict(B=body,J=target))
    def predict(self,cut):
        blocks=[];used={};counts={}
        for n in self.channels:
            prior=None;used[n]=[];counts[n]=len(self.t[n])
            for lag in (0,.020,.060,.120):
                at=cut-lag;i=bisect_right(self.t[n],at)-1;ok=i>=0
                v=self.rows[n][i].astype("f8") if ok else np.zeros(WIDTHS[n])
                age=min(.12,at-self.t[n][i]) if ok else .12
                blocks.extend((v,np.abs(v),[age,float(ok)]))
                if prior is not None:blocks.append(prior-v)
                prior=v;used[n].append(i)
        feat=np.concatenate(blocks)
        value=float(np.maximum(0.,np.expm1((feat-self.mean)/self.scale@self.coef+self.mu)))
        return value>=1.9910740651307515,dict(prediction=value,indices=used,counts=counts)
    def save(self,p):
        arrays={}
        for n in self.channels:
            for suffix,vals in (("native",self.t[n]),("received_host",self.host[n]),("value",self.rows[n])):
                arrays[n+"_"+suffix]=np.asarray(vals)
        np.savez(p,**arrays)
