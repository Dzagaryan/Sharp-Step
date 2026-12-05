from pathlib import Path
import csv,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((HERE/name).open()))
def sel(rows,**kw):return next(r for r in rows if all(str(r[k])==str(v) for k,v in kw.items()))
groups=[]
def orig(name,lab):
    row=sel(read(name+'-effects.csv'),depth='1.0',label=lab)
    p=sel(read(name+'-table.csv'),depth='1.0',label=lab)
    return [float(row[k]) for k in ('mean','lo','hi')]+[float(p['on_time_pct'])]
def rep(name,load):
    r=sel(read(f'repair/{name}/effects.csv'),depth='1.0',load=load,label='plan');p=sel(read(f'repair/{name}/table.csv'),depth='1.0',load=load,label='plan')
    return [float(r[k]) for k in ('mean','lo','hi')]+[100*float(p['timely'])]
groups=[('DEV · исходный',orig('live-dev','correct')),('TEST · исходный',orig('live-test','correct')),('Ремонт · 36 открытых',rep('opened','dedicated')),('Новые 24 · выделенный CPU',rep('confirm','dedicated')),('Новые 24 · конкурент CPU',rep('confirm','contended'))]
fig,axes=plt.subplots(1,2,figsize=(9,3.8),width_ratios=[2.5,1.3],layout='constrained')
for j,(key,(v,a,b,pct)) in enumerate(groups):
    c='#1a7568' if v>0 else '#ae4a37';axes[0].errorbar(v,j,xerr=[[v-a],[b-v]],c=c,fmt='o',capsize=3);axes[1].plot(pct,j,'o',color=c)
axes[0].axvline(0,color='#444444',lw=.8);axes[0].axvline(.01,color='#777777',ls=':',lw=.8);axes[0].set_yticks(range(len(groups)),[a for a,_ in groups]);axes[1].set_yticks(range(len(groups)),['']*len(groups))
axes[0].set_xlabel('Уменьшение RMS следа цели, px192');axes[1].set_xlabel('В срок за 5 мс, %');axes[1].axvline(95,color='#777777',ls=':',lw=.8);axes[1].set_xlim(55,103)
for ax in axes:ax.invert_yaxis();ax.spines[['top','right']].set_visible(False)
fig.savefig(HERE/'controller-effects.png',dpi=180)
