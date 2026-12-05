"""Render the primary route-paired estimates without mixing motor and optical clocks."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

root=Path(__file__).resolve().parent
main=json.loads((root/"summary-joint.json").read_text())
route=json.loads((root/"routing.json").read_text())
sets=[
    ("Команды только до съёмки",main["contrasts"]["newS/newS → newJ/newS"]["epe"]),
    ("Команды только после съёмки",main["contrasts"]["newS/newS → newS/newJ"]["epe"]),
    ("Команды до и после съёмки",main["contrasts"]["newS/newS → newJ/newJ"]["epe"]),
    ("Команды и выбор метода каждые 12 кадров¹",route["contrasts"]["S-sensor → SJ-full"]["epe"]),
    ("Командная сборка и фиксированная GS8 raw²",main["against_controls"]["F8/raw"]["epe"]),
    ("Идеальный выбор по будущей ошибке²",route["contrasts"]["F8/raw → oracle-full"]["epe"])]
fig,ax=plt.subplots(figsize=(9.8,4.5),layout="constrained")
for i,(_,entry) in enumerate(sets):
    q=entry["mean"];lo,hi=entry["ci95"]
    ax.errorbar(q,i,xerr=[[q-lo],[hi-q]],fmt="o",color="#206c80" if i<4 else "#83513e",capsize=3,lw=2,ms=6)
ax.set_yticks(range(len(sets)),[s for s,_ in sets])
ax.invert_yaxis()
ax.axvline(0,c="#657481",lw=1)
ax.axvline(.020,c="#a84233",lw=1.5,ls="--",label="Проектная цель +0,020 px")
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.3f}".replace(".",",")))
ax.set_xlim(-.024,.024)
ax.set_xlabel("Снижение ошибки конца 12-кадрового трека, px при ширине 192")
ax.set_title("Непрерывные команды на 12 маршрутах в симуляторе Go2",loc="left",weight="bold",pad=12)
ax.legend(loc="upper right",frameon=False,fontsize=9)
ax.grid(axis="x",alpha=.16);ax.tick_params(axis="y",length=0)
for side in ("left","top","right"):ax.spines[side].set_visible(False)
fig.supxlabel("Точки — средние по маршрутам, отрезки — парные 95% интервалы.  ¹ К сенсорному выбору методов.  ² К GS8 raw.",fontsize=8,color="#36454e")
fig.savefig(root/"paired-quality.png",dpi=165,metadata={"Software":"SharpStep"})
