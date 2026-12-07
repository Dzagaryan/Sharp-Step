"""Run a ground-geometry, close-surface or paired-training pilot on delivered packets and noisy RGB8."""
import argparse
from pathlib import Path
import cv2
import joblib
import numpy as np
from PIL import Image
import torch

from study_data import HERE,PREVIOUS,ARMS,FLAGS,IDENTITY,motion_maps,predictor,save_json
from restore import RobotRestorer
from screen import configure, SEEDS
from selection import digest
from ground_optics import GroundOptics
from ground_plane import foot_plane
from optical_fusion import OpticalFusion
from depth_range import DepthRangeFusion

from outer_field import OuterField
from edge_spill import SpillRestorer, REGIMES as SPILL_REGIMES

PILOTS=("ground","wide","limited","two_step","contrast","absolute","random_sign","fixed_edge","free_edge",*SPILL_REGIMES)
class PilotRestorer(RobotRestorer):
    def __init__(self,name,arm,seed=SEEDS[0],device="cuda"):
        configure()
        self.use_p,self.use_c,self.use_s=ARMS[arm]
        self.device=device;self.name=name;self.arm=arm
        norm=PREVIOUS.parent/"go2-deblur-multimodal-20261204/normalization.npz"
        with np.load(norm) as f:self.sm,self.sd,self.cm,self.cd=[f[k].reshape(1,10,-1) for k in ("sm","sd","cm","cd")]
        if name=="ground":
            root=HERE/"ground-plane"
            self.plane=joblib.load(root/(arm+".joblib"))
            with np.load(root/"train/data.npz") as f:z=f["targets"];self.bounds=(z.min(0),z.max(0))
            net=GroundOptics();path=HERE/"ground-optics/fits"/f"ground-{arm}-{seed}/best.pt"
        elif name in SPILL_REGIMES:
            net=SpillRestorer(name);path=HERE/"edge-spill/fits"/f"{name}-{arm}-{seed}/best.pt"
        elif name in ("fixed_edge","free_edge"):
            net=OuterField(name);path=HERE/"outer-field/fits"/f"{name}-{arm}-{seed}/best.pt"
        elif name in ("wide","limited","two_step"):
            net=OpticalFusion("usr") if name=="two_step" else DepthRangeFusion(name)
            path=HERE/"near-walls/fits"/f"{name}-{arm}-{seed}/best.pt"
        elif name in ("contrast","absolute","random_sign"):
            recipe="contrast" if arm=="rgb" and name=="random_sign" else name
            net=OpticalFusion("usr");path=HERE/"paired-contrast"/recipe/"fits"/f"usr-{arm}-{seed}/best.pt"
        else:raise ValueError(name)
        self.weights=path;net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"));self.net=net.to(device).eval()

    def prepare(self,rgb,rec=None,center=None):
        if rgb.dtype!=np.uint8 or rgb.shape!=(216,384,3):raise ValueError("Expected 384x216 linear RGB8")
        if self.use_p and (rec is None or center is None):raise ValueError("The camera path requires a recording and the exposure centre time")
        obs=rec.frame(center,self.use_c,self.use_p) if rec is not None else {}
        sensor=obs.get("s",np.zeros((1,10,50),"f4"));cmd=obs.get("c",np.zeros((1,10,21),"f4"))
        standard=np.clip((sensor-self.sm)/self.sd,-8,8) if self.use_s else np.zeros_like(sensor)
        control=np.clip((cmd-self.cm)/self.cd,-8,8) if self.use_c else np.zeros_like(cmd)
        if self.use_p:
            poses=predictor("feature",-1)(sensor,cmd,obs["gyro"],FLAGS["off"])
            finite=motion_maps(poses,False);rr=poses.copy();rr[:,:,:3]=0;rot=motion_maps(rr,False)
        else:finite=rot=IDENTITY[None]
        def tensor(a):return torch.as_tensor(a,dtype=torch.float32,device=self.device)
        args=(tensor(rgb[None].copy()).permute(0,3,1,2)/255,tensor([[0,0]]),tensor(np.stack((finite,rot),axis=1)),tensor(standard),tensor(control))
        if self.name=="ground":
            thumb=cv2.resize(rgb,(12,6),interpolation=cv2.INTER_AREA).astype(float).ravel()/255
            pts=np.array([[45,32,1],[190,110,1],[340,185,1.]])
            ray=finite[0,::2].astype("f8")@pts.T;flow=ray[:,:2]/ray[:,2:]-pts.T[None,:2]
            feet=foot_plane(sensor[0]) if self.use_s else np.zeros(3)
            x=np.r_[thumb,flow.ravel(),control.ravel(),standard.ravel(),feet][None,self.plane["mask"]]
            plane=self.plane["regression"].predict(self.plane["scaler"].transform(x)).clip(*self.bounds)
            args=(*args,tensor(plane))
        return args

    @torch.inference_mode()
    def __call__(self,rgb,rec=None,center=None):
        out=self.net(*self.prepare(rgb,rec,center))
        return out[0].clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()

@torch.inference_mode()
def replay(names):
    from ground_optical_inputs import FloorInputs
    val=FloorInputs("development_validation")
    eligible=[i for i in sorted({i for i,j in val.data.new_keys})]
    keys=[(eligible[0],0),(eligible[0],7),(eligible[1],8),(eligible[5],98),(eligible[-1],149)]
    for name in names:
        records=[]
        for arm in ARMS:
            m=PilotRestorer(name,arm,device="cpu");opened={}
            for i,j in keys:
                route=val.routes[i];motion=Path(route.r["motion"])
                if i not in opened:opened[i]=m.open(motion,motion.parents[1]/"wire.json")
                expected,_=val.batch([(i,j,0,0)],arm,device="cpu")
                if name!="ground":expected=expected[:-1]
                working=m.prepare(route.x[j],opened[i],(j+.5)/30)
                for a,b in zip(working,expected,strict=True):torch.testing.assert_close(a,b,rtol=0,atol=2.e-5)
                out=m(route.x[j],opened[i],(j+.5)/30)
                ref=m.net(*expected)[0].clamp(0,1).mul(255).round().byte().permute(1,2,0).numpy()
                delta=np.abs(out.astype("i2")-ref.astype("i2"))
                if delta.max()>1:raise ValueError((name,arm,j,delta.max()))
                records.append(dict(arm=arm,route=route.r["key"],frame=j,max_input_diff=max(float((a-b).abs().max()) for a,b in zip(working,expected)),
                                    max_rgb8_diff=int(delta.max()),different_channels=int(np.count_nonzero(delta)),weights=str(m.weights.relative_to(HERE))))
        save_json(HERE/"diagnostics"/("pilot-robot-replay-"+name+".json"),dict(name=name,tests=records))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--replay",nargs="+",choices=PILOTS)
    p.add_argument("--model",choices=PILOTS);p.add_argument("--arm",choices=ARMS);p.add_argument("--motion",type=Path);p.add_argument("--wire",type=Path)
    p.add_argument("--center-s",type=float);p.add_argument("--image",type=Path);p.add_argument("--out",type=Path);p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    if a.replay:replay(a.replay)
    else:
        if not (a.model and a.arm and a.image and a.out):p.error("Provide model, arm, image and output")
        if a.arm!="rgb" and (a.motion is None or a.center_s is None):p.error("Provide motion archive and exposure centre")
        m=PilotRestorer(a.model,a.arm,device=a.device);rgb=np.asarray(Image.open(a.image).convert("RGB"))
        Image.fromarray(m(rgb,m.open(a.motion,a.wire),a.center_s)).save(a.out)
