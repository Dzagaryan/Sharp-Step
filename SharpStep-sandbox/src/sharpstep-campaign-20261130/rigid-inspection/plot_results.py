"""Family-paired inspection errors and the achieved trajectory after the lateral command."""
import csv,sys
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from setup import D,read

def draw(split):
    d=D/split
    routes=list(csv.DictReader((d/'routes.csv').open()))
    ticks=list(csv.DictReader((d/'ticks.csv').open()))
    spec=read(d/'design.json')
    onset={r['clip_id']:r['packet']['start'] for r in spec['clips']}
    gate=read(D/'gate.json')
    chosen=list(dict.fromkeys([gate['best'],'mpc','plan']))
    colors={gate['best']:'#34444d','mpc':'#167983','plan':'#bd5327'}
    names={gate['best']:'Лучший обычный ('+gate['best']+')','mpc':'MPC с текущей командой','plan':'MPC с объявленным планом'}
    fig,ax=plt.subplots(1,2,figsize=(11,4.2),width_ratios=[1.55,1],layout='constrained')
    for arm in chosen:
        series=defaultdict(list)
        for r in ticks:
            if r['arm']==arm:
                k=round((float(r['t'])-onset[r['clip']])*1000)
                series[k].append(float(r['err']))
        xs=sorted(series)
        ax[0].plot(xs,[np.mean(series[k]) for k in xs],lw=2,c=colors[arm],label=names[arm])
    ax[0].axvline(0,c='#777777',ls='--',lw=1)
    ax[0].axvline(480,c='#777777',ls='--',lw=1)
    ax[0].set(xlabel='Время от начала бокового манёвра, мс',ylabel='Горизонтальная ошибка, px192',title='Положение фактической цели на тактах 50 Гц')
    ax[0].legend(frameon=False,fontsize=8)
    fam=sorted(set(r['family'] for r in routes))
    for f in fam:
        vals=[np.mean([float(r['error']) for r in routes if r['family']==f and r['arm']==arm]) for arm in chosen]
        ax[1].plot(range(len(chosen)),vals,c='#869196',alpha=.65,lw=.8,marker='o',ms=2)
    for i,arm in enumerate(chosen):
        ax[1].scatter(i,np.mean([float(r['error']) for r in routes if r['arm']==arm]),c=colors[arm],s=45,zorder=3)
    ax[1].set(xticks=range(len(chosen)),xticklabels=chosen,ylabel='Ошибка за всё окно, px192',title='Парные семьи, среднее двух направлений')
    for a in ax:
        a.spines[['right','top']].set_visible(False)
        a.grid(axis='y',color='0.9',lw=.6)
    fig.savefig(d/'inspection.png',dpi=180)
if __name__=='__main__':draw(sys.argv[1])
