"""Apply the frozen decoder to the same independent exposures and causal inputs."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]
sys.path.insert(0,str(RUNS/"north-star-motion-dev-v1"))
import sealed_inputs

sys.path.insert(0,str(RUNS/"gs20-estimated-motion-training-v1"))
from study import cal, load_model, ARCHIVE
from restore_selective import SelectiveRestorer, mean_rgb_change
from render import write_json


def psnr(sse, size):
    return float(10*np.log10((255.**2)*size/max(.25,sse)))


def metrics(img,ref):
    d = img.astype("f8")-ref
    squared = d*d
    sse = float(squared.sum())
    crop = squared[8:-8,8:-8]
    return dict(psnr=psnr(sse,d.size),crop8=psnr(crop.sum(),crop.size),
                ssim=float(structural_similarity(img,ref,channel_axis=2,data_range=255)),sse=sse,n=d.size)


def score_route(c,restorer,blind,blind_reg,output_root=HERE):
    key = c["clip_id"]
    dest=output_root/"scores"/f"{key}.json"
    if dest.exists():
        return
    # The official input builder reads only telemetry, command availability and frame times.
    sealed_inputs.PACKAGE=HERE
    data=sealed_inputs.prepare(key)
    ids = json.loads((HERE/"design.json").read_text())["frame_ids"]
    rows = []
    with np.load(output_root/"frames"/f"{key}.npz") as z:
        images = {k:z[k] for k in z.files}
    frame_to_idx={int(v):j for j,v in enumerate(images["frame_id"])}
    zero=np.zeros((5,6))
    for i in ids:
        j=frame_to_idx[i]
        for noisy,field in ((False,"raw"),(True,"raw_noisy")):
            img,prev,ref=images[field][j],images[field][frame_to_idx[i-1]],images["sharp"][j]
            photon = cal.base_rgb(img,True)
            md = mean_rgb_change(img,prev)
            # Cache the exact same image when several methods choose the same output.
            scores = {"raw":metrics(img,ref),"photon":metrics(photon,ref)}
            enabled = {}
            for src,pose,net,reg,threshold in (
                ("c",data["C_joint"][i],restorer.net,restorer.reg,4),
                ("s",data["S_joint"][i],restorer.net,restorer.reg,8),
                ("blind",zero,blind,blind_reg,4)):
                configurations = [(src,False)]
                if noisy:
                    configurations.append((src+"_aware",True))
                for name,aware in configurations:
                    fallback = "photon" if aware else "raw"
                    if md>4:
                        reconstructed = cal.apply(net,reg,img,pose,aware)
                        active = metrics(reconstructed,ref)
                    else:
                        active = scores[fallback]
                    scores[name] = active if md>threshold else scores[fallback]
                    enabled[name] = md>threshold
                    if src=="s":
                        scores[name+"_gate4"] = active
                        enabled[name+"_gate4"] = md>4
            rows.append(dict(clip=key,seed=c["seed"],i=i,noisy=noisy,change=md,
                             history_valid=bool(data["history_valid"][i]),enabled=enabled,metrics=scores))
    write_json(dest,rows)
    print("scored",key,flush=True)


if __name__=="__main__":
    specs=json.loads((HERE/"design.json").read_text())["clips"]
    if len(sys.argv)>1:
        specs=[c for c in specs if c["clip_id"] in sys.argv[1:]]
    restorer=SelectiveRestorer()
    blind=load_model(ARCHIVE/"blind.pt")
    with (ARCHIVE/"strength.pkl").open("rb") as f:
        blind_reg=pickle.load(f)["blind"]
    for c in specs:
        score_route(c,restorer,blind,blind_reg)
