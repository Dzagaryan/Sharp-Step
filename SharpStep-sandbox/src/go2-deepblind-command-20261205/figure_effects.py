"""Publication-size paired effect figure using final family bootstrap intervals."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from textwrap import fill
from envrun import ROOT
from publish_results import ARCH, INPUTS

def create(gains):
    contrasts = ("matched_C_vs_A","strongest_D_vs_C","matched_B_vs_A","matched_C_vs_B","true_vs_both_off")
    fig, (left, right, ax) = plt.subplots(1, 3, figsize=(8.5, 6), sharey=True,
                                         gridspec_kw={"width_ratios":[1.05,1.05,1.15]})
    fig.subplots_adjust(left=.01, right=.985, bottom=.12, top=.82, wspace=.06)
    for panel, side, title in ((left,"reference","С чем сравнили"),(right,"new","Какую модель проверили")):
        panel.set_title(title+" · DeepBlind",loc="left",fontsize=10)
        panel.set_xlim(0,1)
        panel.axis("off")
        for i,key in enumerate(contrasts):
            model,condition=gains["fresh"][key,"strong"][side].split("/")
            arch,arm=model.rsplit("-",1)
            inputs=INPUTS["C" if condition=="both_off" else arm]
            subtitle=ARCH[arch]
            if key=="true_vs_both_off":
                subtitle+=" (те же веса)"
            y_row=len(contrasts)-1-i
            panel.text(0,y_row+.10,fill(inputs,27),ha="left",va="center",fontsize=10)
            panel.text(0,y_row-.30,fill(subtitle,32),ha="left",va="center",fontsize=8.5,color="#465b60")
    y=np.arange(len(contrasts))[::-1]
    ax.axvline(0,color="#536874",lw=1)
    ax.axvline(5,color="#888",lw=.8,ls="--")
    for split,label,offset,color,marker in (("fresh","Основной тест",.11,"#166688","o"),("reversal","Развороты",-.11,"#bd672c","s")):
        vals=[gains[split][key,"strong"] for key in contrasts]
        mid=np.array([float(r["gain"]) for r in vals])
        lo=np.array([float(r["low"]) for r in vals]);hi=np.array([float(r["high"]) for r in vals])
        ax.errorbar(mid,y+offset,xerr=[mid-lo,hi-mid],fmt=marker,color=color,markersize=4,capsize=2,lw=1.3,label=label,zorder=3)
    ax.set_yticks([]);ax.set_ylim(-.6,len(contrasts)-.4)
    ax.set_xlabel("Снижение MSE на сильном движении, %")
    ax.grid(axis="x",alpha=.18);ax.set_axisbelow(True)
    ax.spines[["top","right","left"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.50, .995), frameon=False, ncols=2)
    fig.savefig(ROOT/"results"/"strong-effects.pdf",bbox_inches="tight")
    fig.savefig(ROOT/"results"/"strong-effects.png",dpi=220,bbox_inches="tight")
    plt.close(fig)
