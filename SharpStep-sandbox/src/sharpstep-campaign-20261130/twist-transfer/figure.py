from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
here=Path(__file__).resolve().parent
r=json.loads((here/"results.json").read_text())["groups"]["all"]
z=json.loads((here/"uncertainty-results.json").read_text())
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
colors=["#147d77","#ba5b23","#5765a7"]
for color,k,label in zip(colors,("ordinary","mixed","veto"),("Eight executed branches","Executed composite","Undisclosed veto")):
    q=r[k]["gains"]["state"];yy=np.array(q["mean"])[:,3];lo,hi=np.array(q["ci"])[:,:,3]
    xx=[20,55,100,160];a.plot(xx,yy,"o-",color=color,label=label,lw=2,ms=4);a.fill_between(xx,lo,hi,color=color,alpha=.12)
a.axhline(0,color="0.5",lw=.8);a.set(xticks=[20,55,100,160],xlabel="Forecast horizon (ms)",ylabel="Reduction in ray error (px at width 192)")
a.legend(frameon=False,fontsize=8)
probs=np.array(list(map(float,z["execution_probability"])))
for k,label,color in (("state","Sensors alone","#555555"),("always","Full plan response",colors[1]),("confidence","Probability-scaled response",colors[0])):
    xx=[q["expected_absolute"][k]["mean"][2][2] for q in z["execution_probability"].values()]
    b.plot(probs,xx,"o-",label=label,color=color,ms=3,lw=2)
floor=[q["absolute_floor"]["mean"][2][2] for q in z["execution_probability"].values()]
b.plot(probs,floor,ls="--",color="0.45",label="Two-outcome lower bound")
b.set(xlabel="Probability that the issued composite is executed",ylabel="100-ms ray error (px at width 192)",ylim=(0,7));b.legend(frameon=False,fontsize=8)
for ax in (a,b):
    ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.14)
for ext in ('png','pdf'):
    fig.savefig(here/("command-execution."+ext),dpi=185)
