from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
data=json.loads((here/"fusion-results.json").read_text())
order=(("hold","Последняя координата"),("S","Датчики"),("J","Выданные команды"),
       ("SJ","Датчики + команды"),("visual_velocity","Скорость по RGB"),
       ("visual_SJ","Скорость по RGB + датчики и команды"),("truth_pose_depth","Истинные поза и глубина"))
fig,ax=plt.subplots(figsize=(9.0,4.25),layout="constrained")
for i,(key,label) in enumerate(order):
    rows=data["by_route_epe"]["all"][key]
    xs=list(rows.values())
    shade="#177e71" if key.startswith("visual") else "#5e6875"
    ax.scatter(xs,i+np.linspace(-.13,.13,len(xs)),s=10,color=shade,alpha=.46,zorder=2)
    estimate=data["methods"]["all"][key]["epe"]
    lo,hi=estimate["ci95"]
    ax.plot([lo,hi],[i,i],linewidth=2.9,color=shade,zorder=3)
    ax.plot(estimate["mean"],i,"D",markersize=5,color=shade,zorder=4)
ax.set_yticks(range(len(order)),[name for _,name in order]);ax.invert_yaxis()
ax.set_xlim(0,1.67)
ax.set_xlabel("Ошибка проекции в момент применения, пиксели при ширине 192")
ax.set_title("Что знает контроллер о положении ближней точки",loc="left",fontweight="bold",pad=12)
ax.text(0,-.27,"У всех один RGB. Точки — 12 стартов, ромб — среднее, отрезок — 95% ДИ.",
        transform=ax.transAxes,fontsize=8.5,color="#414650")
ax.grid(axis="x",alpha=.2);ax.spines[["top","right","left"]].set_visible(False)
ax.tick_params(axis="y",length=0)
fig.savefig(here/"motor-time-error.png",dpi=160,bbox_inches="tight")
