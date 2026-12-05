"""Plot end-to-end latency and near-tracking error from the same actual robot builds."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parent
R=json.loads((ROOT/"result.json").read_text())
arms=R["arms"]
labels={"C":"Команда + датчики","S":"Датчики","F2":"2 мс, Photon","F8":"8 мс, Photon","R2":"2 мс, сырой","R8":"8 мс, сырой"}
cs={"C":"#bb4724","S":"#194d7c","F2":"#30725d","F8":"#689d71","R2":"#60437a","R8":"#8b739b"}
fig,axes=plt.subplots(1,2,figsize=(12,5.4),layout="constrained")
ax,br=axes
for name in labels:
    v=arms[name]
    if v["p95_scheduled_ms"] is None or v["epe"] is None:continue
    ax.scatter(v["p95_scheduled_ms"],v["epe"],color=cs[name],s=100 if name=="C" else 55,label=labels[name],marker="D" if name=="C" else "o")
ax.axvline(1000/30,ls="--",color="#666",lw=1,label="Период 33,33 мс")
ax.set_xlabel("Плановый центр → запись в привод, p95, мс")
ax.set_ylabel("Ошибка конца ближнего трека, px при ширине 192")
ax.set_title("Скорость и точность одной сборки",loc="left",weight="bold",fontsize=12)
ax.grid(alpha=.18);ax.legend(frameon=False,fontsize=9,ncol=2)
cmap=colormaps["viridis"]
for i,g in enumerate(R["deadlines"]):
    y=np.array(g["delta_m"][:-1])*100
    br.plot(np.arange(len(y))*20,y,color=cmap((i//3+.7)/3.8),lw=1.3,alpha=.8,ls=("-","--",":")[i%3])
br.axhline(5,ls="--",color="#ac4526",label="Допуск 5 см",lw=1.7)
speed = [Line2D([0],[0],color=cmap((i+.7)/3.8),label=f"{v} м/с") for i,v in enumerate(("0,18","0,42","0,68"))]
turn = [Line2D([0],[0],color="#4b4b4b",ls=k,label=v) for k,v in zip(("-","--",":"),("Налево","Направо","Прямо"))]
br.legend(handles=speed+turn+[br.lines[-1]], frameon=False, fontsize=8, ncol=2, loc="upper left")
br.set_title("Цена задержки первого торможения",loc="left",weight="bold",fontsize=12)
br.set_xlabel("Добавлено к первому моторному такту, мс")
br.set_ylabel("Дополнительный выкат относительно идеала, см")
br.grid(alpha=.18)
for a in axes:a.spines[["right","top"]].set_visible(False)
fig.suptitle("Go2 в симуляторе · 30 кадров/с · 9 сочетаний хода и поворота",weight="bold",fontsize=15)
fig.savefig(ROOT/"quality-latency.png",dpi=165,facecolor="white")
