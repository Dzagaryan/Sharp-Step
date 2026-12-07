"""Can image content alone reveal the motion that the old nonblind debloomer consumes?"""
from collections import defaultdict
import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
import torch
from study_data import HERE, PREVIOUS, FLAGS, Inputs, save_json, write_rows, motion_maps, predictor
from fit_study import build_model
from screen import configure
from data import baseline

SIDE=48
yf=np.fft.fftfreq(SIDE)[:,None];xf=np.fft.rfftfreq(SIDE)[None]
freq=np.hypot(xf,yf);angle=np.arctan2(yf,xf)%np.pi
usable=(freq>.035)&(freq<.49)
groups=(np.digitize(freq,[.09,.16,.26,.38])*8+(angle/np.pi*8).astype(int).clip(0,7))[usable]
counts=np.bincount(groups,minlength=40).clip(1)
window=np.outer(np.hanning(SIDE),np.hanning(SIDE))

def signatures(route):
    folder=HERE/"diagnostics/rgb-signatures";folder.mkdir(exist_ok=True)
    file=folder/(route.r["key"]+".npy")
    if file.exists():return np.load(file)
    out=[]
    for frame in route.x:
        gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY).astype("f4")
        # At camera resolution, thin high frequencies are attenuated along the blur direction.
        features=[cv2.resize(gray,(12,6),interpolation=cv2.INTER_AREA).ravel()/255]
        for y in (22,84,146):
            for x in (22,118,214,310):
                patch=gray[y:y+SIDE,x:x+SIDE]
                power=np.abs(np.fft.rfft2(window*(patch-patch.mean())))**2
                logp=np.log1p(np.bincount(groups,weights=power[usable],minlength=40)/counts)
                features.append((logp-logp.mean())/5)
        out.append(np.concatenate(features))
    result=np.stack(out).astype("f4");np.save(file,result);return result

def unpack(bank):
    image=np.concatenate([signatures(r) for r in bank.routes])
    c=np.concatenate([a[:,[0,2,4,6,9]].reshape(len(a),-1) for a in bank.commands])
    s=np.concatenate([a[:,[0,2,4,6,9]].reshape(len(a),-1) for a in bank.sensors])
    native=np.concatenate([predictor("feature",r.fold)(r.s,r.c,r.g,FLAGS["off"]) for r in bank.routes])
    truth=np.concatenate([r.truth for r in bank.routes])
    # Motion reversed around the exposure centre produces the same equally weighted optical kernel.
    # Choose one representative, using only training labels. Validation predictions have no truth input.
    disp=(2*baseline.projected_pixels(truth,1.)).mean(2)
    reverse=(disp[:,-1]-disp[:,0])@np.array([.8660254,.5])<0
    canonical=np.where(reverse[:,None,None],truth[:,::-1],truth)
    return image,s,c,native,truth,canonical
def aggregate(rows):
    res={}
    for col in ("projection_mse","restored_mse"):
        g=defaultdict(lambda:defaultdict(list))
        for r in rows:g[r["source"]][r["family"]].append(r[col])
        res[col]={k:float(np.mean([np.mean(v) for v in m.values()])) for k,m in g.items()}
    return res

@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    configure();tr=Inputs("train");va=Inputs("validation")
    train,valid=unpack(tr),unpack(va)
    target=train[-1].reshape(len(train[0]),-1)
    mean=target.mean(0);sd=target.std(0).clip(.00005)
    weight=np.concatenate([np.where(r.strength>=4.37,3.,1.) for r in tr.routes])
    estimates={"no_motion":np.zeros_like(valid[3]),"native_sensor_prediction":valid[3],"true_motion":valid[4]}
    for mode,c_on,s_on in (("image_spectrum",False,False),("image_spectrum_commands",True,False),
                           ("image_spectrum_sensors",False,True),("image_spectrum_commands_sensors",True,True)):
        def pack(data):
            image,s,c=data[:3]
            return np.concatenate([image,s if s_on else np.zeros_like(s),c if c_on else np.zeros_like(c)],1)
        reg=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=3,max_features=.4,n_jobs=2,random_state=1262219)
        reg.fit(pack(train),(target-mean)/sd,sample_weight=weight)
        result=(reg.predict(pack(valid))*sd+mean).reshape(-1,5,6)
        result-=result[:,2:3].copy()
        estimates[mode]=result
    ref_net=build_model("consistency").cuda().eval()
    ref_net.load_state_dict(torch.load(PREVIOUS/"fits/consistency-B-642501/best.pt",weights_only=True,map_location="cpu"))
    byid={ij:k for k,ij in enumerate(va.keys)}
    outrows=[]
    true_pixels=2*baseline.projected_pixels(valid[4],1.)
    for source,path in estimates.items():
        pixels=2*baseline.projected_pixels(path,1.)
        delta=np.minimum(((pixels-true_pixels)**2).sum(-1).mean((1,2)),((pixels[:,::-1]-true_pixels)**2).sum(-1).mean((1,2)))
        for start in range(0,len(va.hard),4):
            chunk=va.hard[start:start+4];ix=[byid[ij] for ij in chunk]
            a,sharp=va.batch([(i,j,0,0) for i,j in chunk],"path")
            x,xy,_,s,c=a;guide=torch.as_tensor(motion_maps(path[ix],False),device=x.device)
            out=ref_net(x,xy,guide,s,c,c[:,:,:12]).clamp(0,1).mul(255).round()
            mse=(out-sharp.mul(255).round()).square().mean((1,2,3)).tolist()
            for b,(i,j) in enumerate(chunk):
                r=va.routes[i].r
                outrows.append(dict(source=source,route=r["key"],family=r["family"],frame=r["ids"][j],
                                    projection_mse=float(delta[ix[b]]),restored_mse=mse[b]))
    write_rows(HERE/"diagnostics/visual-motion-frames.csv",outrows)
    summary=aggregate(outrows)
    save_json(HERE/"diagnostics/visual-motion.json",dict(train=len(weight),validation_strong=len(va.hard),means=summary,
              metric="projection MSE sums x and y, selects smaller forward/reverse displacement error; restored linear RGB8 MSE"))
    print(summary)
if __name__=="__main__":run()
