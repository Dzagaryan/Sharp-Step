"""Visualize the measured price of missed deadlines on all prospectively assigned routes."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parent
design=json.loads((root/"design.json").read_text())
specs={q["clip_id"]:q for q in design["clips"]}
methods=("S0","E6")
colors=("#49758c","#bf562e")
def excursion(folder,s):
    with np.load(folder/"body-truth.npz") as data:
        t=data["time_s"];x=data["root_pos_w"][:,0]
    cue=s["signal_s"]
    knots=np.r_[cue,t[(t>cue)&(t<cue+design["horizon_s"])],cue+design["horizon_s"]]
    return 100*(np.interp(knots,t,x).max()-np.interp(cue,t,x))

fig,(dist,age)=plt.subplots(1,2,figsize=(11.6,6.4),sharey=True,layout="constrained")
xlim_ms=220
rows=design["assignments"]
miss_x=xlim_ms+25
for i,(route,turn) in enumerate(rows):
    spec=specs[route]
    calib=[root/"clock"/f"{route}-{turn}-{h}" for h in design["calibration_doses_ms"]]
    costs=np.array([excursion(f,spec) for f in calib]);costs-=costs[0]
    boundary=next((n for n,d in enumerate(costs[:-1]) if d>5+1e-7),len(costs)-1)
    safe_log=json.loads((calib[boundary-1]/"clock.json").read_text())
    last_ms=1000*(safe_log["brake_tick"]/50-spec["signal_s"])
    if costs[-1]>5+1e-7:
        age.plot([0,last_ms],[i,i],color="#c1cebf",lw=4,zorder=1,solid_capstyle="butt")
    costs_live=[]
    for j,(a,color) in enumerate(zip(methods,colors,strict=True)):
        folder=root/"cases"/f"{route}-{turn}-{a}-stop"
        baseline=excursion(calib[0],spec)
        extra=excursion(folder,spec)-baseline
        d=json.loads((folder/"controller.json").read_text())["actual_stop_write"]
        delta=(j-.5)*.24
        age_value=miss_x if d is None else (d["native_s"]-spec["signal_s"])*1000
        age.scatter(age_value,i+delta,marker="x" if d is None else ("o","D")[j],s=35,color=color,zorder=3)
        dist.scatter(extra,i+delta,marker="x" if d is None else ("o","D")[j],s=35,color=color,zorder=3)
        costs_live.append(extra)
    dist.plot(costs_live,[i-.12,i+.12],color="#9da6a5",lw=1,zorder=0)
dist.set_yticks(np.arange(len(rows)),[f"{r[-2:]} · {specs[r]['speed']:.2f} м/с · ".replace(".",",")+("налево" if b=="left" else "направо") for r,b in rows])
dist.invert_yaxis()
dist.axvline(5,color="#972d3b",ls="--",label="Допуск +5 см")
dist.set_xlabel("Дополнительный выкат относительно немедленного, см")
age.set_xlim(-6,miss_x+14)
age.set_xticks([0,50,100,150,200,miss_x],["0","50","100","150","200","пропуск"])
age.set_xlabel("Сигнал → фактическая тормозная команда, мс")
dist.set_title("Цена задержки и пропуска",loc="left",weight="bold",fontsize=12)
age.set_title("Моторный ответ и допустимый срок",loc="left",weight="bold",fontsize=12)
for ax in (age,dist):
    ax.grid(axis="x",alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
legend=[Line2D([0],[0],ls="",marker=m,color=c,label=l) for m,c,l in zip(("o","D"),colors,("Исходная S0","Совместная E6"))]
legend+=[Line2D([0],[0],ls="--",color="#972d3b",label="Допуск +5 см"),Line2D([0],[0],color="#c1cebf",lw=4,label="Подтверждённый допустимый интервал"),Line2D([0],[0],marker="x",ls="",color="#394c50",label="Пропуск")]
fig.legend(handles=legend,loc="outside lower center",ncol=3,frameon=False,fontsize=9)
fig.suptitle("12 новых движений Go2 · физическая симуляция · 30 кадров/с",fontsize=15,weight="bold")
fig.savefig(root/"action-deadlines.png",dpi=165)
