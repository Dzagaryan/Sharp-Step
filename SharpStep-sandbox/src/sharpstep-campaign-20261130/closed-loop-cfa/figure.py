"""Family-paired mechanical deviations for actual native closed-loop image control."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from design import D

def run(stage):
    fx=json.loads((D/stage/'effects.json').read_text())
    rows=[('tiny','mhc','Обученный ISP к MHC'),('tiny','wiener','Обученный ISP к Wiener + MHC'),('tiny-plan','mhc-plan','Обученный ISP к MHC, оба с планом'),('tiny-plan','tiny','Добавление плана к обученному ISP')]
    if 'tiny-matched' in fx:rows.append(('tiny-matched','mhc','Обученный ISP в том же слоте, к MHC'))
    fig,ax=plt.subplots(figsize=(8,3.8),constrained_layout=True)
    for i,(a,b,title) in enumerate(rows):
        v=fx[a][b];ys=len(rows)-i
        ax.scatter(v['values'],np.linspace(-.11,.11,len(v['values']))+ys,color='#93B2BF',zorder=2,s=20)
        mu=v['reduction'];lo,hi=v['ci95']
        ax.errorbar(mu,ys,xerr=[[mu-lo],[hi-mu]],marker='o',ms=6,color='#134D62',capsize=3,zorder=3)
    ax.axvline(0,color='#9a9d9c',lw=1)
    ax.axvline(.2,color='#B77735',lw=1,ls='--')
    ax.set_yticks(range(1,len(rows)+1),[r[2] for r in rows][::-1])
    ax.set_xlabel('Снижение физической ошибки наведения, px192')
    ax.set_title('Движущаяся цель · налево хуже, направо лучше',loc='left')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0);ax.grid(axis='x',alpha=.16)
    fig.savefig(D/stage/'mechanical-effects.png',dpi=180);plt.close(fig)
if __name__=='__main__':
    import sys
    run(sys.argv[1])
