import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from bank import HERE
c=json.loads((HERE/'validation/scale.json').read_text());t=json.loads((HERE/'test/results.json').read_text())
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
n=np.array([18,54,100,174])
for field,label,color in [('blind','Common prior','#8c7557'),('informed','Known actuator write','#176a83'),('midpoint_epe','Perfect difference, predicted midpoint','#55854e')]:
    yy=[c[str(i)]['horizons']['50']['estimates'][field]['mean'] for i in n]
    ax[0].plot(n,yy,marker='o',label=label,color=color)
ax[0].set(xlabel='Training families',ylabel='Mean error (px192)',title='24 validation routes, 50 ms')
ax[0].legend(frameon=False,fontsize=8)
for key,lab,cc,dx in [('gain','Fitted response','#176a83',-.12),('oracle_response_gain','True response, same early midpoint','#55854e',.12)]:
    xx=np.array([0,1]);v=[t['horizons'][h][key] for h in ('20','50')];y=np.array([q['mean'] for q in v]);ci=np.array([q['ci95'] for q in v])
    ax[1].errorbar(xx+dx,y,yerr=[y-ci[:,0],ci[:,1]-y],label=lab,color=cc,marker='o',linestyle='',capsize=3)
ax[1].axhline(.1,color='#963e2f',ls='--',lw=1,label='0.10 px192 threshold')
ax[1].set(xticks=[0,1],xticklabels=['20 ms','50 ms'],xlim=(-.48,1.48),ylabel='Decrease in early EPE (px192)',title='48 independent test routes')
ax[1].legend(frameon=False,fontsize=8)
for a in ax:a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.15)
fig.savefig(HERE/'learning-curve.png',dpi=180)
