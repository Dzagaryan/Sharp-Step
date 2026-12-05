"""GT-template observer on dense native physics; each small point is one of three terrain starts."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

H=Path(__file__).resolve().parent
def read(p):
    return json.loads((H/p).read_text())

def main(path):
    main=read("results.json")
    quad=read("quadrature.json")
    kinds=[("coarse48_observes_coarse48","5 мс\n48"),("dense48_observes_dense48","0,25 мс\n48"),
           ("192_observes_192","0,25 мс\n192"),("768_observes_768","0,25 мс\n768"),
           ("1536_observes_1536","0,25 мс\n1536")]
    x=np.arange(len(kinds))
    fig,ax=plt.subplots(figsize=(8.8,4.8),layout="constrained")
    for ms,color,label,offset in [("8","#17665f","GS8",-.045),("20","#a74c1c","GS20",.045)]:
        avg=[]; data=[]
        for i,(key,_) in enumerate(kinds):
            source=main if i<2 else quad
            rows=[(v["exposures"] if i<2 else v)[ms]["classification"][key] for v in source["families"].values()]
            scores=[r["correct"]/r["total"] for r in rows]
            data.append(scores);avg.append(np.mean(scores))
        tx=x+offset
        ax.plot(tx,avg,color=color,marker="o",lw=2.6,ms=7,label=label+" · среднее",zorder=3)
        for tick,scores in zip(tx,data,strict=True):
            ax.scatter(tick+np.array([-.06,0,.06]),scores,facecolor="white",edgecolor=color,
                       linewidth=.9,s=22,alpha=.9,zorder=2)
    ax.axhline(1/3,color="#666",lw=1.,ls="--")
    ax.text(3.95,1/3+.013,"Случайный выбор 1/3",ha="right",fontsize=9,color="#444")
    ax.set(xticks=x,xticklabels=[s for _,s in kinds],ylim=(.26,1.08),
           xlabel="Интервал между позами / число выборок света за кадр",
           ylabel="Доля верных решений по одному RAW",
           title="Различимость трёх манёвров в первом кадре Go2")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.16)
    ax.legend(frameon=False,loc="center right",bbox_to_anchor=(1.005,.52))
    fig.savefig(path,dpi=160)
    plt.close(fig)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,default=H/"early-readout.png")
    main(ap.parse_args().output)
