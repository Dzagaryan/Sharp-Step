from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
tags=['3p','6e','6emt','4p','4prep']
labels=['3P, 1 поток','6E, 1 поток','6E, 2 потока','4P, 1 поток','4P, повтор']
fig, (ax,bx)=plt.subplots(1,2,figsize=(10,3.8),layout='constrained',gridspec_kw={'width_ratios':[1.2,1.3]})
tab=[json.loads((HERE/f'outcomes-{s}.json').read_text()) for s in tags]
y=np.arange(len(tags))[::-1];full=[];base=[];lost=[]
for d in tab:
    x=d['coverage']['50']['rgb'];full.append(100*(360-x['late_full'])/360);lost.append(100*x['none']/360);base.append(100*x['base_only']/360)
ax.barh(y,full,color='#376d84',label='Полная коррекция');ax.barh(y,base,left=full,color='#8db4a0',label='Только ранняя версия');ax.barh(y,lost,left=np.array(full)+base,color='#d7cfbf',label='Нет текущего RGB')
ax.axvline(95,color='#634629',ls='--',lw=1);ax.set_yticks(y,labels);ax.set_xlim(0,100);ax.set_xlabel('К сроку 33⅓ мс, % из 360 кадров')
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.4),ncol=2,frameon=False,fontsize=8)
for i,(yy,d) in enumerate(zip(y,tab)):
    mean,lo,hi,_=d['contrasts']['50']['33-rgb-vs-base_refit']['epe'];color='#376d84' if mean>=0 else '#ad6c4a'
    bx.errorbar(mean,yy,xerr=[[mean-lo],[hi-mean]],fmt='o',ms=6,capsize=4,lw=1.6,color=color)
bx.axvline(0,color='#444',lw=.8);bx.axvline(.02,color='#84732e',ls=':',lw=1)
bx.set_xscale('symlog',linthresh=.055,linscale=.8);ticks=[-1,-.3,-.05,0,.03,.06];bx.set_xticks(ticks,[str(t).replace('.',',') for t in ticks]);bx.set_yticks(y,[]);bx.set_ylim(ax.get_ylim());bx.grid(axis='x',alpha=.14);bx.set_xlabel('Снижение ошибки к refit, px192')
fig.suptitle('Слабый свет 50/20 · фактически принятые RGB · 15 миров',fontsize=12)
fig.savefig(HERE/'deadline-and-track.png',dpi=180)
