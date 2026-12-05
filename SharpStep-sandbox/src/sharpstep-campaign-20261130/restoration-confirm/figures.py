from pathlib import Path
import json
import importlib.util
import sys
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
NET=HERE.parent/"temporal-network"
sys.path.insert(0,str(NET))
from inputs import previous,sequence,build
s=importlib.util.spec_from_file_location("photo_compare_models",NET/"evaluate.py")
neural=importlib.util.module_from_spec(s);s.loader.exec_module(neural)
sys.path.insert(0,str(HERE.parent/"variance-bm3d"))
from operator_bm3d import apply

def plot_metrics():
    info=json.loads((HERE/"results.json").read_text())
    fig,ax=plt.subplots(1,2,figsize=(10.5,3.5),layout="constrained")
    for a,metric,label in zip(ax,(0,2),("Выигрыш полного RGB, дБ","Снижение конечной EPE, px192")):
        key="rgb" if metric==0 else "joint"
        for off,seed,color,text in ((-.065,"841135","#286b8c","Основное обучение"),(.065,"841136","#b45827","Повтор обучения")):
            rows=[info["full"][l]["seeds"][seed]["chosen"][key]["comparisons"]["all_classical"] for l in ("50","200","1000")]
            v=np.array([r["gain"][metric] for r in rows]);ci=np.array([r["ci"][metric] for r in rows]).T
            a.errorbar(np.arange(3)+off,v,yerr=[v-ci[0],ci[1]-v],fmt="o",capsize=4,color=color,label=text)
        a.axhline(0,color="#444444",lw=.75)
        a.axhline(.20 if metric==0 else .020,color="#555555",ls="--",lw=1,label="Целевой прирост")
        a.set(xticks=np.arange(3),xticklabels=["50","200","1000"],xlabel="Электроны белого за 8 мс",ylabel=label)
        a.spines[["top","right"]].set_visible(False)
    ax[0].legend(fontsize=8,loc="lower left");ax[1].legend(fontsize=8,loc="upper right")
    fig.suptitle("90 независимых маршрутов Go2 • парные 95% интервалы")
    fig.savefig(HERE/"quality-and-track.png",dpi=170);fig.savefig(HERE/"quality-and-track.pdf");plt.close(fig)

def example():
    # The first assigned route, first window, sixth image, and image-center crop are fixed.
    key="0001";start=38;i=5;light=50;ms=20
    with np.load(HERE/"motion"/(key+".npz")) as z:
        clock,arrival,gyro=previous.reference.sensors(z)
    with np.load(HERE/"images"/key/f"{start}.npz") as z:
        sharp=z["sharp"][1:];raw=z["raw_50_20"][-12:];centers=z["centers"][1:]
    obs=sequence(raw,clock,arrival,gyro,centers,light,ms)
    photo=obs[:,:,:,3:6]
    classical=[previous.restore_color(v) for v in build(photo,125)["four_detail"]]
    var=float(json.loads((HERE.parent/"variance-bm3d/selection.json").read_text())["50"]["by_shutter"]["20"].split("/")[1])
    bm=build(apply(raw,light,ms,var),125)["four"]
    nets=neural.output(neural.weights(841135,("rgb","video")),obs,light,ms)
    items=[("Резкий эталон",sharp),("Наблюдение",raw),("Photon + 4 кадра",classical),("BM3D + 4 кадра",bm),
           ("Однокадровая сеть",nets["rgb"]),("Временная сеть",nets["video"])]
    fig,axes=plt.subplots(2,len(items),figsize=(15.3,3.9),layout="constrained")
    for j,(label,stack) in enumerate(items):
        frame=stack[i]
        for ax,img in ((axes[0,j],frame),(axes[1,j],frame[81:135,144:240])):
            ax.imshow(img,interpolation="nearest");ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_visible(False)
        axes[0,j].set_title(label,fontsize=10)
        if j:
            loss=np.square(frame.astype(float)-sharp[i]).mean()
            axes[1,j].set_xlabel(f"{10*np.log10(255**2/loss):.2f} дБ",fontsize=10)
    axes[0,0].set_ylabel("Полный кадр",fontsize=9);axes[1,0].set_ylabel("Центр, 96×54",fontsize=9)
    fig.suptitle("Один и тот же GS20, 50 e⁻/8 мс • первый назначенный маршрут, шестое наблюдение окна")
    fig.savefig(HERE/"fixed-image-example.png",dpi=160);plt.close(fig)

if __name__=="__main__":
    cv2.setNumThreads(1);torch.set_num_threads(2);plot_metrics();example()
