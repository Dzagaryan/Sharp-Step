"""Publication-size paired effect figure using final family bootstrap intervals."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from envrun import ROOT,OLD

def create(gains):
    contrasts=(("matched_C_vs_A","Все датчики сверх RGB"),
        ("strongest_D_vs_C","Команды сверх датчиков"),
        ("matched_B_vs_A","Траектория сверх RGB"),
        ("matched_C_vs_B","Сырые датчики сверх траектории"),
        ("true_vs_both_off","Все команды на одних весах"))
    fig,ax=plt.subplots(figsize=(7.1,3.8),layout="constrained")
    y=np.arange(len(contrasts))[::-1]
    ax.axvline(0,color="#536874",lw=1)
    ax.axvline(5,color="#888",lw=.8,ls="--")
    for split,label,offset,color,marker in (("fresh","Основной тест",.11,"#166688","o"),("reversal","Развороты",-.11,"#bd672c","s")):
        vals=[gains[split][key,"strong"] for key,title in contrasts]
        mid=np.array([float(r["gain"]) for r in vals])
        lo=np.array([float(r["low"]) for r in vals]);hi=np.array([float(r["high"]) for r in vals])
        ax.errorbar(mid,y+offset,xerr=[mid-lo,hi-mid],fmt=marker,color=color,markersize=4,capsize=2,lw=1.3,label=label,zorder=3)
    ax.set_yticks(y,[v for k,v in contrasts]);ax.set_ylim(-.6,len(contrasts)-.4)
    ax.set_xlabel("Снижение MSE на сильном движении, %")
    ax.grid(axis="x",alpha=.18);ax.set_axisbelow(True)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.005),frameon=False,ncols=2)
    fig.savefig(ROOT/"results"/"strong-effects.pdf",bbox_inches="tight")
    fig.savefig(ROOT/"results"/"strong-effects.png",dpi=220,bbox_inches="tight")
    plt.close(fig)
