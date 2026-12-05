"""One fixed camera frame and the paired outcomes of the preregistered gain controller."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from evaluate import BASE, HERE,RawCamera,Stream,mosaic
from sensor import PROFILES,record


def srgb(a):
    x=np.asarray(a,dtype="f4")/255
    return np.clip(np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055),0,1)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p=BASE/"cfa-camera-transfer"
    des=json.loads((p/"design.json").read_bytes())
    missions=sorted(des["folds"]["train"]|des["folds"]["holdout"])
    mission=sorted(des["folds"]["holdout"])[0]
    start=des["test"][0]
    saved=json.loads((HERE/"scores-all-sites"/mission/f"{start}.json").read_bytes())["dark"]
    profiles={int(k):v["measured"] for k,v in json.loads((HERE/"calibrations.json").read_bytes()).items()}
    rng=np.random.default_rng([871154,missions.index(mission),start,0])
    rng.permutation([40,125,3500,18000])
    with np.load(p/"data/test"/mission/f"{start}.npz") as a:
        clean=a["sharp"]
    model=RawCamera().model
    state={i:Stream(model) for i in (1600,2000)}
    outs=[]
    for i,frame in enumerate(clean[:7]):
        scene=mosaic(frame).astype("f4")/255
        e=rng.poisson(scene*125)
        noise=rng.normal(size=e.shape)
        row=rng.normal(size=(len(e),1))
        outs=[frame]
        for iso,s in state.items():
            raw=record(e,noise,row,iso)
            (_,rgb),_=s.process(raw,iso,profiles[iso],125,12)
            np.testing.assert_allclose(np.mean((rgb.astype("f4")-frame)**2),saved[str(iso)][i]["compact"][0],atol=1e-6,rtol=0)
            outs.append(rgb)
    fig=plt.figure(figsize=(11.6,6.3),layout="constrained")
    grid=fig.add_gridspec(2,4,height_ratios=[1,1.2])
    x,y,w,h=144,72,96,72
    for j,(im,label) in enumerate(zip([outs[0],*outs],["Кадр из поездки PIL-2","Опора, фрагмент","ISO 1600","ISO 2000"])):
        ax=fig.add_subplot(grid[0,j])
        ax.imshow(srgb(im if j==0 else im[y:y+h,x:x+w]),interpolation="nearest")
        if j==0:ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor="#ef7725",linewidth=2))
        ax.set_title(label,fontsize=11)
        ax.axis("off")
    full=json.loads((HERE/"results.json").read_bytes())["groups"]["dark"]
    ax=fig.add_subplot(grid[1,:2])
    labels=["800","1600","2000","12800"]
    for k,color,title in (("compact","#006c76","Камерная сеть"),("classic","#a94d2b","Wiener и MHC")):
        ax.plot(np.arange(4),[full[k]["means"][l]["db"] for l in labels],marker="o",color=color,label=title)
    ax.set_xticks(np.arange(4),labels)
    ax.set_xlabel("ISO")
    ax.set_ylabel("Полный RGB, дБ")
    ax.set_title("Одинаковые 125 e⁻ при белом, 12 мс",fontsize=11)
    ax.legend(frameon=False,fontsize=9)
    ax.grid(axis="y",alpha=.22)
    result=json.loads((HERE/"confirm/results.json").read_bytes())["groups"]
    ax=fig.add_subplot(grid[1,2:])
    for y0,(sce,m,label) in enumerate([("jumps","compact","Скачки · сеть"),("jumps","classic","Скачки · классика"),
                                       ("smooth","compact","Плавно · сеть"),("smooth","classic","Плавно · классика")]):
        r=result[sce][m]["two_vs_all"]
        v=r["mean"];lo,hi=r["ci"]
        ax.errorbar(v,y0,xerr=[[v-lo],[hi-v]],fmt="o",color="#006c76" if m=="compact" else "#a94d2b",capsize=3)
    ax.set_yticks(range(4),["Скачки · сеть","Скачки · классика","Плавно · сеть","Плавно · классика"])
    ax.invert_yaxis()
    ax.axvline(0,color="black",lw=1)
    ax.axvline(.2,color="#888",ls="--",lw=1)
    ax.grid(axis="x",alpha=.22)
    ax.set_xlabel("Два режима против лучшего соперника, дБ")
    ax.set_title("72 окна, восемь площадок",fontsize=11)
    fig.suptitle("Одинаковая выдержка, выбор усиления до следующего кадра",fontsize=15)
    for ext in ("png","pdf"):
        fig.savefig(HERE/f"gain-and-image.{ext}",dpi=155)


if __name__=="__main__":
    main()
