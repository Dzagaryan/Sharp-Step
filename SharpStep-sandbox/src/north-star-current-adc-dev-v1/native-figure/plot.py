"""Show actual uint8 motor inputs from two sensor front ends at identical physical times and poses."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parents[1]
route="light-switch-04-right-F8-stop"
names=("north-star-agc-native-dev-v1","north-star-adc14-native-dev-v1")
data=[]
for name in names:
    parent=RUNS/name
    p=parent/"cases"/route/"vision"
    design=json.loads((parent/"design.json").read_text())
    clip=next(s for s in design["clips"] if s["clip_id"]=="light-switch-04")
    mixed=clip["light_switch_frame"]
    ids=np.array([mixed-2,mixed+1,mixed+5,mixed+12])
    frames=json.loads((p/"camera.json").read_text())["frames"]
    with np.load(p/"motor-rgb.npz") as receiver,np.load(p/"centers.npz") as pos,np.load(p/"camera.npz") as capture:
        assert np.array_equal(receiver["frame_id"][ids],ids)
        imgs=receiver["enhanced_rgb"][ids];assert np.array_equal(imgs,capture["enhanced_rgb"][ids])
        data.append((imgs,np.array([frames[int(i)]["center_s"] for i in ids]),pos["position_m"][ids],pos["rotation"][ids]))
    assert all(frames[int(i)]["ack_native_s"] is not None for i in ids)
    assert max(data[-1][1]) < clip["signal_s"]
for k in (1,2,3):np.testing.assert_array_equal(data[0][k],data[1][k])
fig,axes=plt.subplots(2,4,figsize=(11,4.5))
fig.subplots_adjust(left=.118,right=.993,bottom=.14,top=.82,wspace=.025,hspace=.04)
fig.suptitle("Что получает привод после падения освещённости в 100 раз",x=.015,y=.98,ha="left",fontsize=16)
for j,sec in enumerate(data[0][1]):
    axes[0,j].set_title(f'{(sec-clip["light_switch_s"])*1000:+.0f} мс',fontsize=11,pad=4)
for i,row in enumerate(data):
    for j,img in enumerate(row[0]):
        ax=axes[i,j];ax.imshow(img,interpolation="nearest");ax.set_axis_off()
for i,label in enumerate(("Усиление по\nкадру i−2,\nвыход RGB8","Текущий код\nАЦП 14 бит\n→ RGB8")):
    fig.text(.014,.65-i*.34,label,fontsize=9,va="center")
fig.text(.015,.032,"Go2, маршрут 04 · одинаковые позы, выдержка 8 мс и Photon · показан зарегистрированный RGB получателя",fontsize=9,color="#344658")
fig.savefig(HERE/"gain-transition.png",dpi=150,facecolor="white",metadata={"Software":"SharpStep"})
