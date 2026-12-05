"""Display independent route effects and their predeclared confidence intervals."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


HERE=Path(__file__).resolve().parent


def main():
    table=json.loads((HERE/"results.json").read_text())["first60"]["width192"]["common"]
    routes=sorted(table["routes"])
    methods=(("native_lk","Штатный LK","#17658a"),("native_affine","Полное аффинное уточнение","#ab4a21"))
    with plt.rc_context({"font.size":11,"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False}):
        fig,axes=plt.subplots(1,2,figsize=(11,6.2),sharey=True)
        fig.subplots_adjust(left=.14,right=.97,bottom=.15,top=.78,wspace=.22)
        fig.suptitle("Замороженная поправка к координате на новых маршрутах Go2",fontsize=16,weight="bold",x=.14,ha="left",y=.97)
        coverage=table["coverage"]
        fig.text(.14,.9,f"{len(routes)} независимых стартов, {coverage['common_points']} общих ближних назначений, "
                 f"{coverage['common_windows']}/{coverage['assigned_windows']} окон с опорой",color="#38464c")
        for ax,metric,factor,target,title in zip(axes,("epe","retention"),(1,100),(.02,-3),
                ("Выигрыш EPE, пиксели на ширине 192","Изменение непрерывного удержания, п.п.")):
            ax.axvline(0,color="#777",lw=1)
            ax.axvline(target,color="#484848",ls="--",lw=1)
            ax.grid(axis="y",color="#dddddd",lw=.55)
            ax.set_axisbelow(True)
            ax.set_title(title,fontsize=11,pad=9)
            for i,(base,label,color) in enumerate(methods):
                effect=table["comparisons"][f"native_fusion vs {base}"]["gain"][metric]
                y=np.arange(len(routes))+(i-.5)*.22
                x=[effect["route_deltas"].get(k,np.nan)*factor for k in routes]
                ax.scatter(x,y,color=color,s=23,zorder=3)
                if effect["ci"] is not None:
                    low,high=np.asarray(effect["ci"])*factor
                    mean=effect["mean"]*factor
                    ax.errorbar(mean,len(routes)+.4+(i-.5)*.3,xerr=[[mean-low],[high-mean]],color=color,fmt="D",
                                capsize=4,markersize=6,lw=1.8)
            ax.axhline(len(routes)-.45,color="#aaaaaa",lw=.8)
            ax.set_ylim(len(routes)+1.2,-.8)
        axes[0].set_yticks([*range(len(routes)),len(routes)+.4],labels=[*(k.rsplit("-",1)[-1] for k in routes),"Среднее"])
        axes[0].set_ylabel("Маршрут")
        items=[Line2D([],[],ls="",marker="o",color=c,label=l) for _,l,c in methods]
        items.append(Line2D([],[],ls="--",color="#484848",label="Порог проекта"))
        fig.legend(handles=items,loc="lower center",bbox_to_anchor=(.52,.035),ncol=3,frameon=False)
        fig.savefig(HERE/"route-effects.png",dpi=150,facecolor="white")
        plt.close(fig)


if __name__=="__main__":
    main()
