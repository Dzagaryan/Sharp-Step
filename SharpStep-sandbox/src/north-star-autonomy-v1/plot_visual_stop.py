"""Draw the recorded paced Go2 experiment, using original images and body odometry."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation,Slerp

HERE = Path(__file__).resolve().parent
LIVE = HERE.parent / "north-star-visual-stop-mixture-live-v1"
rows = json.loads((LIVE/"summary.json").read_text())["events"]
row = next(r for r in rows if r["n_red"]==4)
case = LIVE/"cases"/(row["clip"]+"-standardstop")
t0 = json.loads((case/"controller.json").read_text())["signal_s"]
pre, new = row["first"]
assert pre==new+1
fig = plt.figure(figsize=(11.5,7.5), facecolor="white", layout="constrained")
fig.get_layout_engine().set(h_pad=.12,w_pad=.13)
grid = fig.add_gridspec(3,6,height_ratios=[.17,1.,1.67])
title=fig.add_subplot(grid[0,:]);title.axis("off")
title.text(0.,.98,"Когда робот успевает увидеть смену сигнала",weight="bold",fontsize=20,va="top")
title.text(0.,.02,"Реальные изображения камеры и положение корпуса Go2 в симуляторе  •  30 кадров/с  •  50 моторных тактов/с",fontsize=10,color="#405065",va="top")
with np.load(case/"vision/camera.npz") as f:
    captured=f["enhanced_rgb"]
    titles=("Зелёная экспозиция","4 из 24 подкадров красные","Полностью красная экспозиция")
    for j,i in enumerate((new-1,new,new+1)):
        ax=fig.add_subplot(grid[1,2*j:2*j+2]);ax.imshow(captured[i]);ax.axis("off")
        ax.set_title(f"Кадр {i} · {titles[j]}",fontsize=10,loc="left",weight="bold",pad=4)
colors=("#22549d","#d86624")
names=("Прежний детектор","Детектор смеси")
a=fig.add_subplot(grid[2,:3])
for y,r in enumerate(rows):
    lo,hi=r["native_event"]
    a.plot([lo,hi],[y,y],lw=2,color="#a8b2bb")
    a.scatter(lo,y,s=95,facecolor="white",edgecolor=colors[0],linewidth=2,zorder=3,label=names[0] if y==0 else None)
    a.scatter(hi,y,s=25,color=colors[1],zorder=4,label=names[1] if y==0 else None)
a.set(yticks=np.arange(5),yticklabels=[str(r["n_red"])+"/24" for r in rows],xlim=(0,65),ylim=(4.5,-.5),
      xlabel="От смены света до записи в привод, мс",ylabel="Красные подкадры")
a.set_title("Реакция на всех пяти фазах",loc="left",weight="bold",fontsize=13)
a.grid(axis="x",alpha=.18); a.legend(fontsize=9,loc="lower right",frameon=False)
b=fig.add_subplot(grid[2,3:])
ideal=HERE.parent/"north-star-visual-stop-mixture-v1"/"cases"/(row["clip"]+"-idealstop")
with np.load(ideal/"body-truth.npz") as z:
    q=z["root_quat_wxyz"]
    direction=Slerp(z["time_s"],Rotation.from_quat(q[:,[1,2,3,0]]))(t0).apply([1.,0.,0.])[:2]
    direction/=np.linalg.norm(direction)
for j,key in enumerate(("standardstop","mixturestop")):
    folder=LIVE/"cases"/(row["clip"]+"-"+key)
    with np.load(folder/"body-truth.npz") as f:
        t=f["time_s"];pos=f["root_pos_w"][:,:2]@direction
    tick0=json.loads((folder/"controller.json").read_text())["actual_stop_write"]["native_s"]
    t_all=np.r_[t0,t[(t>t0)&(t<t0+1.4)],t0+1.4]
    advance=(np.interp(t_all,t,pos)-np.interp(t0,t,pos))*100
    assert abs(float(advance.max())-row["forward_cm"][j])<.002
    b.plot((t_all-t0)*1000,advance,color=colors[j],lw=2,label=names[j])
    b.scatter((tick0-t0)*1000,(np.interp(tick0,t,pos)-np.interp(t0,t,pos))*100,color=colors[j],zorder=3,s=23)
    peak=advance.argmax()
    b.plot((t_all[peak]-t0)*1000,advance[peak],marker="o",ms=4,color=colors[j])
b.set_title("Путь корпуса при 4/24",loc="left",weight="bold",fontsize=13)
b.set(xlabel="Время после смены света, мс",ylabel="Смещение вперёд, см",xlim=(-12,1410))
b.grid(alpha=.18); b.legend(fontsize=9,loc="lower right",frameon=False)
b.text(.98,.97,f'Разность максимального выката {row["path_gain_cm"]:.2f} см'.replace(".",","),ha="right",va="top",transform=b.transAxes,fontsize=10)
for axis in (a,b):
    axis.spines[["right","top"]].set_visible(False)
fig.savefig(HERE/"visual-stop-paced.png",dpi=160,bbox_inches="tight",facecolor="white")
