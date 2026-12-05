from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from data import HERE
phase=sys.argv[1]
r=json.loads((HERE/phase/'families.json').read_text())
colors={'flat':'#215A85','wave':'#E08731','uneven':'#459C84'}
fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
ax=axes[0]
rows=[x for x in r if x['horizon_ms']==50]
for t,c in colors.items():
    g=[x for x in rows if x['surface']==t]
    ax.scatter([x['q_rms'] for x in g],[x['separation'] for x in g],label=t,color=c,alpha=.85)
ax.set(xlabel='RMS joint target change (rad)',ylabel='Separation of projected points (px192)',title='One actuator update, 50 ms later')
ax.legend(frameon=False,fontsize=8)
ax=axes[1]
results=json.loads((HERE/phase/'results.json').read_text())
for k,c,off,lab in [('blind','#7F8583',-.18,'Common history'),('informed','#175A76',0,'Actual write'),('wrong','#AC653C',.18,'Opposite write')]:
    yy=[results[str(h)]['summary'][k] for h in (4,10)]
    m=np.array([v['mean'] for v in yy]);ci=np.array([v['ci95'] for v in yy])
    ax.errorbar(np.arange(2)+off,m,yerr=np.stack((m-ci[:,0],ci[:,1]-m)),fmt='o',label=lab,color=c,capsize=3)
ax.set(xticks=[0,1],xticklabels=['20 ms','50 ms'],xlim=(-.48,1.48),ylabel='Mean endpoint error (px192)',title=f'{len(rows)} paired native starts')
ax.legend(frameon=False,fontsize=8)
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
fig.savefig(HERE/phase/'point-effect.png',dpi=180)
