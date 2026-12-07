"""Test whether estimated floor geometry improves full-frame restored RGB at fixed weights."""
import csv
import collections
import numpy as np
import torch
from scipy.spatial.transform import Rotation,Slerp
from study_data import HERE,PREVIOUS,Inputs,FLAGS,predictor,save_json,write_rows
from screen import configure
from models import field
from physics_model import wiener_image
from fit_study import build_model
from geometry import A
from data import source

def plane_maps(poses,normal):
    mid=np.empty((len(poses),9,6))
    mid[:,::2]=poses;mid[:,1::2]=(poses[:,:-1]+poses[:,1:])*.5
    R=Rotation.from_rotvec(mid[:,:,3:].reshape(-1,3)).as_matrix().reshape(len(poses),9,3,3).swapaxes(-1,-2)
    shift=np.eye(3)[None,None]-mid[:,:,:3,None]*normal[:,None,None,:]
    return (A@R@shift@np.linalg.inv(A)).astype("f4")
def geometry(r):
    z=source(r.r);t=z["time_s"];ctr=(np.asarray(r.r["ids"])+.5)/30
    q=z["camera_orientation_wxyz"][:,[1,2,3,0]]
    up=Slerp(t,Rotation.from_quat(q))(ctr).as_matrix()[:,2,:]
    return -up/np.maximum(np.interp(ctr,t,z["camera_position_m"][:,2]),.1)[:,None]

@torch.inference_mode()
def run():
    configure()
    from models import field
    net=build_model("consistency").cuda().eval()
    net.load_state_dict(torch.load(PREVIOUS/"fits/consistency-B-642501/best.pt",weights_only=True,map_location="cpu"))
    info={(r["arm"],r["route"],int(r["frame"])):[float(r[x]) for x in ("plane_x","plane_y","plane_z")] for r in csv.DictReader((HERE/"diagnostics/floor-validation.csv").open())}
    yy,xx=np.mgrid[:216,:384]; rays=np.stack([np.ones_like(xx),(191.5-xx)/276,(107.5-yy)/276],-1)
    train_coef=None;rows=[]
    for split in ("train","validation"):
        bank=Inputs(split)
        paths=[predictor("feature",r.fold)(r.s,r.c,r.g,FLAGS["off"]) for r in bank.routes]
        truth=[geometry(r) for r in bank.routes]
        choices=bank.hard[::3] if split=="train" else bank.hard
        num=den=0.
        for start in range(0,len(choices),4):
            chunk=choices[start:start+4]
            args,ref=bank.batch([(i,j,0,0) for i,j in chunk],"path")
            x,xy,p,s,c=args
            y=net(x,xy,p,s,c,c[:,:,:12]).clamp(0,1)
            plane_inv=wiener_image(x,field(p,xy,216,384),x.new_tensor(.045)).clamp(0,1)
            ps=np.stack([paths[i][j] for i,j in chunk])
            for arm in (("oracle_plane",) if split=="train" else ("base","rgb","path","path_commands","path_sensors","full","oracle_plane")):
                if arm=="base":pred=y
                else:
                    plane=np.stack([truth[i][j] if arm=="oracle_plane" else info[arm,bank.routes[i].r["key"],bank.routes[i].r["ids"][j]] for i,j in chunk])
                    H=torch.as_tensor(plane_maps(ps,plane),device=x.device)
                    floor=wiener_image(x,field(H,xy,216,384),x.new_tensor(.045)).clamp(0,1)
                    # Only points close enough for floor parallax to matter. Mask depends
                    # solely on the supplied plane, pixel position and fixed intrinsics.
                    mask=np.clip((np.einsum("bi,hwi->bhw",plane,rays)-.35)/.8,0,1)
                    delta=(floor-plane_inv)*torch.as_tensor(mask[:,None],dtype=x.dtype,device=x.device)
                    if split=="train":
                        num+=((ref-y)*delta).sum().item();den+=delta.square().sum().item()
                        continue
                    pred=y+train_coef*delta
                mse=(pred.clamp(0,1).mul(255).round()-ref.mul(255).round()).square().mean((1,2,3)).tolist()
                for (i,j),v in zip(chunk,mse):
                    r=bank.routes[i].r;rows.append(dict(plane_source=arm,route=r["key"],family=r["family"],frame=r["ids"][j],mse=v))
        if split=="train":train_coef=float(np.clip(num/max(den,1e-8),-2,2))
    write_rows(HERE/"diagnostics/floor-rgb-frames.csv",rows)
    g=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in rows:g[r["plane_source"]][r["family"]].append(r["mse"])
    result={k:float(np.mean([np.mean(v) for v in m.values()])) for k,m in g.items()}
    save_json(HERE/"diagnostics/floor-rgb.json",dict(alpha=train_coef,validation_mse=result,base="Archived consistency-B, fixed; only the additional floor residual changes. Labels used only for training coefficient or oracle row."))
    print(train_coef,result)
if __name__=="__main__":run()
