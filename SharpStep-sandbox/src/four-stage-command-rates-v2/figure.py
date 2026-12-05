from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE/"results.json").read_text())["pairs"]
order = ["200-200-200-0-0","50-50-50-0-0","10-200-200-0-0",
         "200-20-200-0-0","200-200-10-0-0","10-20-10-20-1"]

fig, axes = plt.subplots(1,3,figsize=(13,5.0),sharey=True)
fig.subplots_adjust(left=.16,right=.985,top=.73,bottom=.22,wspace=.16)
fig.suptitle("Управляющие команды и частота доставки датчиков", x=.04, y=.97, ha="left",
             fontsize=18,weight="bold")
fig.text(.04,.875,"Симуляция Go2 · 30 кадров/с · 10 маршрутов · парные 95%-е интервалы",fontsize=11)
for ax, metric, threshold, title in zip(
        axes, ["p95_ms","psnr","epe"], [5,-.10,.020],
        ["Выигрыш до RGB, мс","Разность PSNR, дБ","Избыток ошибки трека, px192"], strict=True):
    for arm,offset,marker,color,label in [
        ("B_gyro",-.13,"o","#087e80","A относительно Б, датчики без ожидания"),
        ("V_gyro",.13,"s","#af581d","A относительно В, ожидание свежих датчиков")]:
        x,lower,upper = [],[],[]
        for k in order:
            v = rows[k][arm]["effects"][metric]
            x.append(v["mean"]);lower.append(v["mean"]-v["lo"]);upper.append(v["hi"]-v["mean"])
        ax.errorbar(x,[i+offset for i in range(len(x))],xerr=[lower,upper],fmt=marker,
                    ms=5,color=color,elinewidth=1.3,capsize=3,label=label)
    ax.axvline(0,color=".65",linewidth=.8)
    ax.axvline(threshold,color="#505050",linestyle="--",linewidth=1.2)
    ax.grid(axis="y",color=".89",linewidth=.6)
    ax.set_axisbelow(True)
    ax.set_title(title,fontsize=11,loc="left",pad=11)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
axes[0].set_yticks(range(6),["200 / 200 / 200","50 / 50 / 50","10 / 200 / 200",
                            "200 / 20 / 200","200 / 200 / 10","10 / 20 / 10 *"])
axes[0].set_ylim(5.5,-.5)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.035,.18),
           frameon=False,ncol=2,fontsize=10)
fig.text(.04,.075,"Частоты в Гц: IMU / энкодеры / контакты. * Доставка +20 мс, сдвиг на полпериода. "
         "Пунктир — граница допуска в данном опыте.",fontsize=9)
fig.text(.04,.032,"Целевой интервал целиком правее границы для времени и PSNR, целиком левее для ошибки. "
         "Для треков доступны 6 из 10 маршрутов.",fontsize=9)
fig.savefig(HERE/"sensor-rates.png",dpi=150)
