"""Equal-family primary comparisons, with secondary clock and exposure positions."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H=Path(__file__).resolve().parent


def main():
    design=json.loads((H/"design.json").read_text())
    report=json.loads((H/"results.json").read_text())["estimates"]
    with (H/"frames.csv").open() as f:rows=list(csv.DictReader(f))
    families=[]
    for spec in design["families"]:
        fam=spec["family"]
        d={mode:np.sqrt(np.mean([float(r["w2_mse"]) for r in rows
                     if r["family"]==fam and r["phase"]=="pre" and r["mode"]==mode])) for mode in ("sensor","plan")}
        families.append(dict(family=fam,surface=spec["terrain"],first_center_ms=spec["first_center_minus_apply_ms"],
                             sensor=d["sensor"],plan=d["plan"],gain=d["sensor"]-d["plan"]))
    with (H/"family-effects.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(families[0]));writer.writeheader();writer.writerows(families)
    fig,ax=plt.subplots(1,2,figsize=(9.7,4),gridspec_kw={"width_ratios":[1,1.5]},layout="constrained")
    lo=min(min(r["sensor"],r["plan"]) for r in families)*.9
    hi=max(max(r["sensor"],r["plan"]) for r in families)*1.06
    ax[0].plot([lo,hi],[lo,hi],ls="--",c=".6",lw=1)
    for surface,label,marker in [("flat","Ровная","o"),("wave","Волнистая","^"),("uneven","Неровная","s")]:
        points=[r for r in families if r["surface"]==surface]
        ax[0].scatter([r["sensor"] for r in points],[r["plan"] for r in points],s=34,marker=marker,label=label)
    ax[0].set(xlabel="Ошибка без плана, px192",ylabel="Ошибка с планом, px192",title="До съёмки, по семействам",
              xlim=(lo,hi),ylim=(lo,hi),aspect="equal")
    ax[0].legend(fontsize=8,frameon=False)
    items=[("all","pre","До съёмки, все"),("all","close","При закрытии, все"),
           ("position_1","pre","Первый центр, до съёмки"),("position_2","pre","Второй центр, до съёмки"),
           ("clock_phase_0","pre","Фаза −10 мс"),("clock_phase_1","pre","Фаза −3⅓ мс"),
           ("clock_phase_2","pre","Фаза +3⅓ мс")]
    ys=np.arange(len(items))[::-1]
    ax[1].axvline(0,c=".6",lw=1)
    ax[1].axvline(.02,c=".75",ls=":",lw=1)
    for y,(group,clock,label) in zip(ys,items):
        q=report[group][clock+"-w2_mse"]["gain"]
        ax[1].errorbar(q["mean"],y,xerr=[[q["mean"]-q["lo"]],[q["hi"]-q["mean"]]],
                       c="#16649a" if y==ys[0] else "#556674",fmt="o",capsize=3)
    ax[1].set(yticks=ys,yticklabels=[v[2] for v in items], xlabel="Снижение ошибки формы, px192 (95% ДИ)",
              title="Эффект плана")
    for a in ax:
        a.spines[["top","right"]].set_visible(False)
    fig.savefig(H/"forecast-effects.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
