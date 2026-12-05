from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
physical = json.loads((HERE/"delivery-results.json").read_text())
study = json.loads((HERE/"results.json").read_text())
s = physical["horizons"]["50"]
fig, (ax,bx) = plt.subplots(1,2,figsize=(11.8,4.35),gridspec_kw={"width_ratios":[1.45,1.]})
metrics = [
   ("Полная телеметрия вместо исходной",study["results"]["50"]["contrast"]["instruments_vs_original"]["pixels"]),
   ("Текущее задание ног, без отбора",study["results"]["50"]["contrast"]["legs_vs_previous"]["pixels"]),
   ("Текущее задание ног по свежести",s["gains_to_routed"]["previous"]),
   ("Та же голова, предыдущее\nотличавшееся задание",s["gains_to_routed"]["routed_no_last_value"]),
   ("Та же голова, предыдущая\nпубликация 500 Гц",s["gains_to_routed"]["routed_no_last_pub"]),
   ("К сильному колёсному прогнозу",s["gains_to_routed"]["wheels_only"]),
]
for i,(label,v) in enumerate(metrics):
    a,b=v["ci"]
    ax.errorbar(v["mean"],i,xerr=[[v["mean"]-a],[b-v["mean"]]],fmt="o",color="#175975",capsize=3)
ax.axvline(0,color="0.35",lw=1)
ax.axvline(.10,color="#ac5a20",lw=1,ls="--",label="Практический ориентир +0,10")
ax.set(yticks=np.arange(len(metrics)),yticklabels=[a for a,_ in metrics],xlabel="Снижение ошибки через 50 мс, px192")
ax.invert_yaxis();ax.grid(axis="x",alpha=.16);ax.legend(loc="lower center",bbox_to_anchor=(.50,-.24),fontsize=8,frameon=False)
ax.set_title("Какую информацию убрали у соперника",loc="left",fontweight="bold",fontsize=11)
z=np.load(HERE/"traces.npz")
v=z["50_previous"]-z["50_legs"];t=z["times"]-z["times"][0]
for use,color,label in ((z["age"]<=.02,"#287485","Свежая смена ≤20 мс"),(z["age"]>.02,"#b46231","Старше 20 мс")):
    ok=use&np.isfinite(v)
    bx.scatter(t[ok],v[ok],s=11,alpha=.72,color=color,label=f"{label}, {ok.sum()} окон")
bx.axhline(0,color=".35",lw=1);bx.grid(alpha=.14);bx.legend(loc="lower left",frameon=False,fontsize=8)
bx.set(xlabel="Секунды от начала отложенного сегмента",ylabel="Выигрыш к предыдущему заданию, px192")
bx.set_title("Окна одного физического проезда",loc="left",fontweight="bold",fontsize=11)
for a in (ax,bx):
    a.spines[["top","right"]].set_visible(False)
fig.suptitle("Go2-W  •  координата до следующего изображения",fontweight="bold",fontsize=15,y=.99)
fig.subplots_adjust(left=.235,right=.99,top=.83,bottom=.22,wspace=.37)
fig.savefig(HERE/"real-pixel-controls.png",dpi=145,bbox_inches="tight")
fig.savefig(HERE/"real-pixel-controls.pdf",bbox_inches="tight")
