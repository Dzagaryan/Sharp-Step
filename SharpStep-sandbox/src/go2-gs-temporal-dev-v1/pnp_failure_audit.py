"""Post-result diagnostic: swap only the rigid transform under identical native PnP fusion."""
import json
from time import perf_counter_ns
import cv2
import numpy as np
from pnp_temporal import HERE,PnPTemporal,FLU_TO_CAMERA,reprojection
from temporal_photon_gs import Fusion,source,grey_half,grayscale,reference_tracks,measure,valid_bounds,warp
from photon_restore import filter_rgb
from spatial_gate_gs import estimate_inputs
from summarize_temporal_photon import trajectory


class GTTransform:
    def __init__(self,data,depth):
        self.data=data;self.depth=depth

    def align(self,current,previous,i,j,dis):
        rot=self.data["rotation"];p=self.data["origin"];g=np.eye(4)
        g[:3,:3]=FLU_TO_CAMERA@(rot[j].T@rot[i])@FLU_TO_CAMERA.T
        g[:3,3]=FLU_TO_CAMERA@(rot[j].T@(p[i]-p[j]))
        m,zz=reprojection(self.depth[i],g)
        earlier=warp(self.depth[j],m,cv2.INTER_NEAREST)
        return m,valid_bounds(m)&(zz>.05)&(abs(earlier-zz)<=.08+.08*zz)


def audit():
    cv2.setNumThreads(1)
    model=cv2.ml.RTrees_load(str(HERE.parent/"go2-gs-spatial-gate-v1/depth-all.xml"))
    out={}
    for clip in ("01","02","03"):
        with np.load(source(clip)/"vision/frames.npz") as f:
            z={k:f[k] for k in ("target","origin","rotation","depth_z_m")}
        with np.load(HERE/f"{clip}-2ms.npz") as f:raw=f["raw"]
        depths=[estimate_inputs(filter_rgb(v,1000,2),model)[0] for v in raw]
        obj=Fusion("C",2,initializer=GTTransform(z,depths))
        images=np.stack([obj(v,i) for i,v in enumerate(raw)])
        rows=[]
        for i in (0,12,24):
            w=slice(i,i+12);s=z["target"][w]
            truth,_,_=reference_tracks(grayscale(s[:1])[0],z["depth_z_m"][w],z["origin"][w],z["rotation"][w],max_depth=1.)
            m=measure(images[w],s,truth);mse=(((images[w].astype(np.float32)-s.astype(np.float32))/255.)**2).mean((1,2,3))
            m["psnr_full"]=float(np.mean(-10*np.log10(mse.clip(1e-12))));rows.append({"scores":{"audit":m}})
        out[clip]=trajectory({"windows":rows},"audit")
    speed={}
    for ms in (2,8):
        times={m:[] for m in ("photon","rgb_flow")}
        for clip in ("01","02","03"):
            file=HERE/f"{clip}-2ms.npz" if ms==2 else source(clip)/"vision/frames.npz"
            with np.load(file) as f:raw=f["raw"]
            for m in (("photon","rgb_flow") if int(clip)%2 else ("rgb_flow","photon")):
                for warm in (True,False):
                    obj=Fusion(m,ms)
                    for i,rgb in enumerate(raw[:5] if warm else raw):
                        t=perf_counter_ns();obj(rgb,i);cost=(perf_counter_ns()-t)*1e-6
                        if not warm:times[m].append(cost)
        speed[str(ms)]={m:{"n":len(v),"p50_ms":float(np.median(v)),"p95_ms":float(np.quantile(v,.95))} for m,v in times.items()}
    (HERE/"pnp-failure-audit.json").write_text(json.dumps(dict(
        status="Post-result diagnostic; no candidate, selection or confirmation. Keep learned Z and native PnP fusion+depth-consistency gate unchanged and substitute only true temporal transform.",
        exact_pose_rgb_depth=out,baselines_same_E24_E25=speed),indent=2)+"\n")


if __name__=="__main__":audit()
