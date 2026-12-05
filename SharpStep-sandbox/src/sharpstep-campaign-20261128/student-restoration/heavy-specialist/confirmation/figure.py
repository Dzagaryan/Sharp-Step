"""Plot a completed registered look with route-level uncertainty and observed effect distributions."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
def main(root,n):
    d=json.loads((root/f'look-{n}.json').read_text())
    rows=d['route_summaries'];obs=d['observed'];vals=obs['estimands']
    fig,(left,right)=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
    colors=['#15627c','#a54622']
    for i,(metric,title) in enumerate([('psnr','Среднее по кадрам'),('pooled','По энергии ошибки')]):
        numbers=sorted(r['methods']['candidate'][metric]-r['methods']['deepgyro'][metric] for r in rows)
        left.step(numbers,np.arange(1,len(numbers)+1)/len(numbers),where='post',label=title,color=colors[i],lw=2)
    left.axvline(-.10,ls=':',color='#333333',lw=1.2,label='Граница −0,10 дБ');left.axvline(0,lw=.8,color='#999999')
    left.set(xlabel='Специализированная сеть минус DeepGyro, дБ',ylabel='Доля наблюдаемых маршрутов',
             title=f'Независимый просмотр, {n} назначений');left.legend(fontsize=8,loc='upper left')
    left.grid(axis='y',alpha=.2)
    sub=d['secondary']['by_causal_motion'];methods=[('inverse','Исходная'),('shuffled','Перемешана'),('candidate','Правильная'),('deepgyro','DeepGyro')]
    positions=np.arange(len(methods))
    for k,offset,label,c in [('lower',-.18,'Слабое движение','#86acb7'),('strong',.18,'Сильное движение','#bd6946')]:
        right.bar(positions+offset,[sub[k]['means'][m]['full_mse'] for m,_ in methods],width=.33,label=label,color=c)
    right.set(xticks=positions,xticklabels=[tag for _,tag in methods],ylabel='Средняя квадратичная ошибка RGB',title='Движение по установленному TRAIN-порогу')
    right.legend(fontsize=8,frameon=False);right.grid(axis='y',alpha=.2)
    for ax in (left,right):
        ax.spines['right'].set_visible(False);ax.spines['top'].set_visible(False)
    fig.savefig(root/f'optical-look-{n}.png',dpi=175);plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--n',type=int,required=True);a=p.parse_args();main(a.root,a.n)
