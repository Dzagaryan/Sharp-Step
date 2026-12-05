"""Visualize route-level joint metric pairs, keeping the scientific gates visible."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
dataset = json.loads((HERE/"routes.json").read_text())
rows = dataset["rows"]
assert len(rows) == 48
colors = {"stop": "#ad4532", "go": "#17619a"}
markers = {"stop":"o", "go":"^"}
fig, axes = plt.subplots(1,2, figsize=(9.4,4.5))
for ax,comp,title in zip(axes, ("R8","L"), ("Относительно GS8 без фильтра", "Относительно автовыдержки с Photon"), strict=True):
    eligible=[r for r in rows if r["comparator"]==comp and r["track_gain_px192"] is not None and r["age_gain_ms"] is not None]
    assert eligible
    if comp=="L":
        min_x, min_y=5,.020
    else:
        min_x, min_y=-1,-.020
    x=[r["age_gain_ms"] for r in eligible];y=[r["track_gain_px192"] for r in eligible]
    xlo=min(x+[0,min_x])-.6; xhi=max(x+[0,min_x])+.8
    ylo=min(y+[0,min_y])-.015;yhi=max(y+[0,min_y])+.015
    ax.add_patch(Rectangle((min_x,min_y),xhi-min_x,yhi-min_y,color="#e5f2e8",zorder=0))
    ax.axvline(min_x,color="#558464",lw=1,ls="--",zorder=1)
    ax.axhline(min_y,color="#558464",lw=1,ls="--",zorder=1)
    for cue in colors:
        block=[r for r in eligible if r["cue"]==cue]
        ax.scatter([r["age_gain_ms"] for r in block], [r["track_gain_px192"] for r in block],
                   marker=markers[cue], color=colors[cue], edgecolor="white", linewidth=.6, s=40, alpha=.8, zorder=2)
    ax.set_xlim(xlo,xhi);ax.set_ylim(ylo,yhi)
    ax.set_title(title,fontsize=11,loc="left",pad=9)
    ax.set_xlabel("Выигрыш по p95 до привода, мс",fontsize=10)
    ax.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("Уменьшение ошибки трекинга, px192",fontsize=10)
fig.suptitle("Короткая выдержка и Photon на двенадцати новых стартах Go2", x=.03,ha="left",fontsize=14)
legend=[Line2D([],[],marker=markers[key],linestyle="",color=colors[key],label=key.upper()) for key in colors]
legend.append(Rectangle((0,0),1,1,color="#e5f2e8",label="Допуск по двум показателям"))
fig.legend(handles=legend,loc="upper left",bbox_to_anchor=(.02,.91),ncols=3,frameon=False,fontsize=9)
fig.subplots_adjust(top=.74,left=.105,right=.975,bottom=.23,wspace=.33)
fig.text(.03,.037,"Одна точка — один маршрут и один сигнал. У каждого сравнения свои пороги. PSNR и удержание проверены отдельно.", fontsize=9,color="#374b5d")
fig.savefig(HERE/"timing-and-track.png",dpi=150,facecolor="white",metadata={"Software":"SharpStep"})
