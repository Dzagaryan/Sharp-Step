"""Track natural scene points on matched rendered frames with frozen image processing."""
import json
import pickle
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from build_stream import HERE, RGB, STARTS, SPECS, save_npz
from score import cal, ARCHIVE, load_model, SelectiveRestorer, mean_rgb_change
from render import write_json

sys.path.insert(0,str(HERE.parents[2]/"restoration"))
sys.path.insert(0,str(HERE.parents[2]))
from evaluate_feature_tracks import grayscale, reference_tracks, follow_tracks, FOCAL_PX, WIDTH
cv2.setNumThreads(1)


def gray(img):
    return cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)


def estimate(img,p,net,reg,noise,change,fallback):
    return cal.apply(net,reg,img,p,noise) if change>4 else fallback


def work(c,model,blind,blind_reg):
    key=c["clip_id"]
    output=HERE/"tracks"/f"{key}.json"
    if output.exists():
        return
    path=HERE/"observations"/f"{key}.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path,allow_pickle=False) as z:
        bank={k:z[k] for k in z.files}
    assert np.isclose(FOCAL_PX*384/WIDTH,276.)
    ids=bank["frame_ids"]
    restored={k:[] for k in ("clean_c","clean_s4","clean_blind","noisy_c","noisy_s4","noisy_blind","photon")}
    used=[]
    used_ids=[]
    zero=np.zeros((5,6))
    for j,i in enumerate(ids):
        if i in [s-1 for s in STARTS]:
            continue
        assert ids[j-1]==i-1
        for noisy,source,prefix in ((False,"raw","clean"),(True,"noisy","noisy")):
            img=bank[source][j]
            change=mean_rgb_change(img,bank[source][j-1])
            fallback=cal.base_rgb(img,noisy)
            for mode,ps,n,r in (("c",bank["C_joint"][j],model.net,model.reg),
                                ("s4",bank["S_joint"][j],model.net,model.reg),("blind",zero,blind,blind_reg)):
                restored[prefix+"_"+mode].append(estimate(img,ps,n,r,noisy,change,fallback))
            if noisy:
                restored["photon"].append(fallback)
            used.append((int(i),noisy,change))
        used_ids.append(int(i))
    restored={k:np.stack(v) for k,v in restored.items()}
    save_npz(HERE/"outputs"/f"{key}.npz",dict(frame_ids=np.array(used_ids),**restored))
    rows=[]
    for start in STARTS:
        ix=[int(np.flatnonzero(ids==i)[0]) for i in range(start,start+12)]
        jx=[used_ids.index(i) for i in range(start,start+12)]
        gs=grayscale(bank["sharp"][ix])
        known,n,depth=reference_tracks(gs[0],bank["depth"][ix],bank["xyz"][ix],bank["world_R_camera"][ix])
        nvis=known.shape[1]
        samples=dict(sharp=gs,raw=grayscale(bank["raw"][ix]),noisy_raw=grayscale(bank["noisy"][ix]))
        samples.update({k:grayscale(a[jx]) for k,a in restored.items()})
        methods={}
        trace={"reference_uv":known,"initial_depth_m":depth}
        for k,stream in samples.items():
            if nvis:
                held,err=follow_tracks(stream,known,2.)
                invalid=~np.isfinite(err[-1])
                penalized=np.where(invalid,2.,np.minimum(2.,err[-1]*.5))
                trace[k+"_held"]=held
                trace[k+"_error_native"]=err
                count=int(held[-1].sum())
                score_sum=float(penalized.sum(dtype="f8"))
                failed=int(invalid.sum())
            else:
                count=failed=0
                score_sum=0.
            methods[k]=dict(epe_sum=score_sum,held=count,flow_invalid=failed)
        save_npz(HERE/"points"/f"{key}-{start}.npz",trace)
        rows.append(dict(start=start,detected=n,visible=nvis,methods=methods))
    write_json(output,dict(clip=key,seed=c["seed"],windows=rows,frame_change=used))
    print("scored",key,flush=True)


if __name__=="__main__":
    model=SelectiveRestorer()
    b=load_model(ARCHIVE/"blind.pt")
    with (ARCHIVE/"strength.pkl").open("rb") as f:
        reg=pickle.load(f)["blind"]
    for item in SPECS:
        if len(sys.argv)==1 or item["clip_id"] in sys.argv[1:]:
            work(item,model,b,reg)
