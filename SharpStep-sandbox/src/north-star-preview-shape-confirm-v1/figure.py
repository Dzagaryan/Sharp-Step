"""Paired effects in each independent family, shown without treating related rays as replicates."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
h=Path(__file__).resolve().parent
r=json.loads((h/'results.json').read_text());fams=list(r['families'])
fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
y=np.arange(9,0,-1)
for ms,off,style,col in [('20',.12,'o','#157454'),('8',-.12,'s','#3169a4')]:
    x=r['geometry'][ms]['all']['canonical']['w2_mse']['H-HP'];ax.scatter(x['values'],y+off,c=col,marker=style,s=45,label='GS'+ms+' мс')
    ci=x['t95'];ax.errorbar([x['mean']],[off],xerr=[[x['mean']-ci[0]],[ci[1]-x['mean']]],fmt=style,ms=8,c=col,capsize=4)
ax.axvline(0,c='#333333',lw=1);ax.axhline(.5,c='#bbbbbb',lw=1);ax.grid(axis='x',alpha=.23)
ax.set_yticks(list(y)+[0],[a.rsplit('-',1)[-1]+' · '+('ровная','волнистая','неровная')[i%3] for i,a in enumerate(fams)]+['Среднее и 95% ДИ'])
ax.set_xlabel('Снижение ошибки H − HP, px192');ax.set_title('Прогноз смаза до первого различающегося показания')
ax.legend(loc='lower right');fig.savefig(h/'family-effects.png',dpi=150);plt.close(fig)
