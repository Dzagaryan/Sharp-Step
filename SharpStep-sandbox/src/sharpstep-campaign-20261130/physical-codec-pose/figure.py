from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
def read(n):return list(csv.DictReader((root/n).open()))
names=['Raw','Резерв после отказа','Короткие стереоопоры','Короткие опоры по сигналу']
modes=['raw','post-buffer','light','demand-buffer']
fig,axes=plt.subplots(1,2,figsize=(10,3.8),sharey=True,layout='constrained')
for ax,stage,n in zip(axes,('new','confirm'),(24,16)):
    deadline=read('deadlines.csv' if stage=='new' else 'extra-deadlines.csv')
    total=read('summary.csv' if stage=='new' else 'extra-summary.csv')
    for j,m in enumerate(modes):
        target='adaptive-new' if stage=='new' and m=='demand-buffer' else stage
        cond=lambda r:r['mode']==m and (stage=='confirm' or r['stage']==target)
        a=next(int(r['useful']) for r in total if cond(r))
        b=next(int(r['useful']) for r in deadline if cond(r) and 33<float(r['ms'])<34)
        c=next(int(r['useful']) for r in deadline if cond(r) and float(r['ms'])==500)
        for tag,v,offset,color in [('33⅓ мс',b,-.22,'#1c5e85'),('500 мс',c,0,'#52a899'),('Без срока',a,.22,'#bec9d2')]:
            ax.barh(j+offset,v,.2,color=color,label=tag if j==0 else '')
            ax.text(v+.22,j+offset,str(v),ha='left',va='center',fontsize=8)
    ax.set_xlim(0,n+1.6);ax.set_xticks(np.arange(0,n+1,4));ax.set_title(f'{n} физических окон')
    ax.set_xlabel('Полезных поворотов, число окон');ax.grid(axis='x',alpha=.14);ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
axes[0].set_yticks(range(4),names);axes[0].invert_yaxis();axes[1].legend(loc='lower right',frameon=False,fontsize=8)
fig.savefig(root/'deadline-pose.png',dpi=180)
