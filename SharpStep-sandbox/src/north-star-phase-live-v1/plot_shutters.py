"""Real shutter windows versus the geometric visibility of the source front-camera path."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
root=Path(__file__).resolve().parent
counts=json.loads((root.parent/"north-star-edge-confirm-v1/last-visibility.json").read_text())
fig,axes=plt.subplots(1,2,figsize=(11.8,4.8),layout="constrained")
cols=["#21617a","#ce6b26"]
for ax,(route,title,xl) in zip(axes,[("edge-confirm-01","Свет сменился между экспозициями",(-36,65)),("edge-confirm-05","Панель исчезла ещё до смены света",(-230,75))],strict=True):
    r=counts[route];sig=r["signal_s"]
    ms=(np.asarray(r["native_time_s"])-sig)*1000;area=np.array(r["panel_center_ray_pixel_counts"])
    chosen=(ms>=xl[0]-4)&(ms<=xl[1]+4)
    ax.plot(ms[chosen],area[chosen],".-", color="#213537",ms=4,lw=1.25)
    ax.axvline(0,color="#b9323e",lw=1.4,ls="--")
    for a,color,band in zip(("S0","S6"),cols,(.02,.13),strict=True):
        folder=root/"cases"/f"{route}-right-{a}-stop"
        rows=json.loads((folder/"vision/camera.json").read_text())["frames"]
        for row in rows:
            lo=1000*(row["open_s"]-sig);hi=1000*(row["close_s"]-sig)
            if lo<xl[1] and hi>xl[0]: ax.axvspan(lo,hi,ymin=band,ymax=band+.09,color=color)
    ax.set_title(title,fontsize=12,weight="bold",loc="left")
    ax.set_xlim(*xl)
    ax.set_ylim(bottom=-max(area[chosen].max()*.28,12))
    upper=ax.get_ylim()[1]
    ax.set_yticks([v for v in ax.get_yticks() if 0<=v<=upper])
    ax.set_xlabel("Время относительно смены света, мс")
    ax.grid(axis="y",alpha=.18);ax.spines[["right","top"]].set_visible(False)
axes[0].set_ylabel("Видимая площадь панели в исходном движении, пикс.")
handles=[Line2D([0],[0],color="#213537",marker=".",label="Панель по физической позе Go2"),
         Line2D([0],[0],color="#b9323e",ls="--",label="Смена света"),
         Patch(color=cols[0],label="Экспозиция S0"),Patch(color=cols[1],label="Экспозиция S6")]
fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False,fontsize=9)
fig.savefig(root/"visibility-and-shutters.png",dpi=160)
