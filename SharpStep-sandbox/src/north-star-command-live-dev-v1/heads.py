"""Frozen 40-TRAIN motion heads and exactly the declared ingress for each vision arm."""
from pathlib import Path
import hashlib

import numpy as np
from photon_servo import PhotonServo
from servo_motion import LAGS, PacketHistory, ServoMotion

ROOT=Path(__file__).resolve().parent
WEIGHTS=ROOT.parent/"north-star-sustained-command-only-v1"


class IssuedHead:
    def __init__(self,arm,params):
        self.channels={"cmd":PacketHistory(0.)}
        if arm=="A":
            self.channels["target"]=PacketHistory(0.)
        self.params=params
        self.last_valid=False

    def predict(self,center,cutoff,mode=None):
        self.last_valid=all(chan.arrivals and chan.arrivals[0]+LAGS[k][-1]<=cutoff+1e-12 for k,chan in self.channels.items())
        if not self.last_valid:
            return np.zeros((5,6),np.float32)
        blocks=[]
        for k,chan in self.channels.items():
            v,age=chan.get(cutoff,LAGS[k])
            blocks.extend((v.ravel(),age,np.diff(v,axis=0).ravel()))
        mean,scale,w,bias=self.params
        return (np.einsum("i,ij->j",(np.concatenate(blocks)-mean)/scale,w,optimize=False)+bias).reshape(5,6).astype(np.float32)


class LiveHead(PhotonServo):
    """Shared camera rule and restoration. Causal input buffers have branch-specific capabilities."""
    def __init__(self,*args,capture,restoration,**kwargs):
        arm=capture.removeprefix("motion_").upper()
        assert arm in ("B","A","S","C") and restoration=="photon_"+arm.lower()
        internal="s" if arm=="S" else "c"
        super().__init__(*args,capture="motion_"+internal,restoration="photon_"+internal,**kwargs)
        self.capture,self.kind,self.arm=capture,restoration,arm
        path=WEIGHTS/f"forty-{arm}.npz"
        with np.load(path) as z:
            params=tuple(z[k] for k in ("mean","scale","weights","intercept"))
        if arm in ("B","A"):
            self.motion=IssuedHead(arm,params)
        else:
            self.motion.models["open",arm+"_joint"]=params
        self.restoration_mode=arm+"_joint"
        self.source_sha256[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        self.source_sha256["heads.py"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.ntelemetry=self.nstance=0

    def choose(self,lock):
        center=(len(self.plan)+.5)/30.
        pose=self.motion.predict(center,lock,mode=self.restoration_mode)
        if not self.motion.last_valid:
            return 8,"startup-fixed"
        a,b=self.pixel_positions(self.decoder.points[::36,::48],self.endpoints(pose,8))
        return (2 if np.quantile(np.linalg.norm(a-b,axis=-1),.75)>=1.5 else 8),self.capture

    def telemetry(self,t,gyro,acc,q,dq,contacts):
        if self.arm in ("B","A"):
            raise RuntimeError("Measured telemetry reached a command-only optical head")
        self.ntelemetry+=1
        self.motion.telemetry(t,gyro,acc,q,dq,contacts)

    def stance(self,t,feet,forces):
        raise RuntimeError("Foot positions are not a feature of these motion heads")

    def ingest_body(self,t,body):
        self.motion.channels["cmd"].add(t,body)

    def ingest_motors(self,t,body,targets):
        if self.arm=="A":
            self.ingest_body(t,body)
            self.motion.channels["target"].add(t,targets)
        elif self.arm=="C":
            self.motion.issued(t,body,targets)
        else:
            raise RuntimeError("Actuation vector reached an unintended optical head")


def save_ingress(photon,destination):
    import json
    buffers={k:{"t":c.measured,"arrived":c.arrivals,"sha256":hashlib.sha256(np.asarray(c.records,dtype=np.float32).tobytes()).hexdigest()}
             for k,c in photon.motion.channels.items() if c.records}
    obj=dict(arm=photon.arm,signals=buffers,telemetry_callbacks=photon.ntelemetry,stance_callbacks=photon.nstance)
    (destination/"optical-ingress.json").write_text(json.dumps(obj,indent=2)+"\n")
