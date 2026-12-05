"""Compute a route-level forest plot with predeclared pooled effects kept visually separate."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

root=Path(__file__).resolve().parent
study=json.loads((root/"results.json").read_text())
picks=[("Sm6/Sm6x","Ускорение камеры\nсенсорный метод","#28658a"),
       ("Pm6/Pm6x","Ускорение камеры\nметод с планом","#367456"),
       ("Sm6x/Pm6x","Добавление команды\nобе камеры ускорены","#97521d")]
fig,axs=plt.subplots(1,3,figsize=(13.1,6.7),sharey=True,sharex=True)
fig.subplots_adjust(left=.10,right=.975,top=.79,bottom=.20,wspace=.13)
lo,hi=[0,5]
for k,_,_ in picks:
    rec=study["stop"]["contrasts"][k]
    lo=min(lo,min(rec["individual_effects"]),min(rec["ci95"]),rec["simultaneous_lower"])
    hi=max(hi,max(rec["individual_effects"]),max(rec["ci95"]))
pad=max(1.,(hi-lo)*.06)
for ax,(k,title,col) in zip(axs,picks,strict=True):
    ans=study["stop"]["contrasts"][k]
    ax.grid(axis="y",color="#dce0e1",linewidth=.6)
    ax.set_axisbelow(True)
    ax.axvline(0,color="#555",lw=1)
    ax.axvline(5,color="#696738",ls="--",lw=1.5)
    ax.scatter(ans["individual_effects"],range(12),color=col,s=32)
    ax.axhline(11.58,color="#acb2b4",lw=.9)
    low,up=ans["ci95"]
    ax.hlines(12.4,low,up,color=col,lw=2)
    ax.plot(ans["point"],12.4,"D",ms=7,color=col)
    ax.plot(ans["simultaneous_lower"],13.28,"|",ms=13,mew=2.2,color=col)
    ax.set_title(title,loc="left",fontsize=13)
    ax.set_xlim(lo-pad,hi+pad)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,unused:f"{x:g}".replace(".",",")))
    ax.set_xlabel("Выигрыш p95, мс")
    ax.tick_params(axis="y",length=0)
    ax.spines[["top","right","left"]].set_visible(False)
axs[0].set_yticks([*range(12),12.4,13.28], [s[-2:] for s in study["routes"]]+["Весь поток","Нижняя\nграница"])
axs[0].set_ylim(14.,-.7)
axs[0].set_ylabel("Новый маршрут")
fig.suptitle("До фактической записи в привод Go2", x=.10, y=.962, ha="left", fontsize=19, fontweight="bold")
fig.text(.10,.889,"Одна и та же сетка камеры 30 Гц. Положительное значение — более раннее использование кадра.",fontsize=11)
items=[Line2D([],[],marker="o",ls="",color="#46515a",label="Один маршрут"),
       Line2D([],[],marker="D",ls="-",color="#46515a",label="Общий p95 и парный 95% интервал"),
       Line2D([],[],marker="|",ms=12,ls="",color="#46515a",label="Нижняя граница с поправкой"),
       Line2D([],[],ls="--",color="#696738",label="Цель +5 мс")]
fig.legend(handles=items,ncol=4,loc="lower left",bbox_to_anchor=(.088,.069),frameon=False,fontsize=9)
fig.text(.10,.039,"По 102 плановых кадра на маршрут и режим, всего 1224 на сравниваемую сборку в STOP. Маршрут — единица повторной выборки.",fontsize=9)
fig.savefig(root/"route-latency.png",dpi=160)
