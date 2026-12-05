"""Produce shareable figures from authorized first-look records."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parent/'compact-confirm'
SECOND=STUDY/'loss-study/independent-90'
DATA=json.loads((HERE/'secondary-and-tails.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
colors=['#23647a','#b45631']
labels=['Равные веса','Обратные веса']
keys=['candidate-deepgyro','inverse_weighted-deepgyro']
fig,axs=plt.subplots(1,2,figsize=(10.5,4.25),layout='constrained')
left,right=axs
for key,txt,col in zip(keys,labels,colors):
    a,b=key.split('-')
    vals=sorted([r[a]['psnr']-r[b]['psnr'] for r in DATA['route_rows']])
    left.step(vals,np.arange(1,91)/90,where='post',color=col,label=txt,linewidth=2)
left.axvline(-.10,color='#505050',ls=':',lw=1)
left.axvline(0,color='#888888',lw=.8)
left.set(xlabel='Разность с DeepGyro, дБ',ylabel='Доля маршрутов с меньшей разностью',
         title='Средний покадровый PSNR, 90 маршрутов',ylim=(-.02,1.02))
left.grid(axis='y',alpha=.2);left.legend(frameon=False,loc='upper left')
for i,(key,txt,col) in enumerate(zip(keys,labels,colors)):
    items=[DATA['strata'][key][s]['within_bin_route_mean'] for s in ('lower','strong')]
    mean=np.array([v['mean'] for v in items])
    ci=np.array([v['ci95_descriptive'] for v in items])
    x=np.arange(2)+.08*(2*i-1)
    right.errorbar(x,mean,yerr=np.stack([mean-ci[:,0],ci[:,1]-mean]),color=col,
                   label=txt,fmt='o',markersize=7,capsize=4,lw=1.8)
right.set(xticks=[0,1],xticklabels=['Слабое движение\n90 маршрутов, 531 кадр','Сильное движение\n85 маршрутов, 369 кадров'],
          xlim=(-.42,1.42),ylabel='Среднее по маршрутам, дБ к DeepGyro',title='Порог движения задан на TRAIN')
right.axhline(0,color='#888888',lw=.8);right.legend(frameon=False,loc='upper right')
right.grid(axis='y',alpha=.2)
fig.savefig(HERE/'motion-and-routes.png',dpi=180)
plt.close(fig)

# Worst frame for each recorded compact, plus a good contrasting frame.
cases=[('038',112,'Самый большой проигрыш модели с равными весами'),
       ('078',127,'Самый большой проигрыш модели с обратными весами'),
       ('007',82,'Самый большой выигрыш модели с обратными весами')]
methods=['noisy','candidate','inverse_weighted','deepgyro','sharp']
titles=['Шумный вход','Равные веса','Обратные веса','DeepGyro','Резкий эталон']
fig,axes=plt.subplots(3,len(methods),figsize=(13.9,5.7),layout='constrained')
for i,(key,frame,desc) in enumerate(cases):
    with np.load(ROOT/'frames'/f'{key}.npz') as f:
        idx=int(np.flatnonzero(f['frame_id']==frame)[0])
        images={s:f[s][idx] for s in ['noisy','sharp']}
    with np.load(ROOT/'scores'/'rgb'/f'{key}.npz') as f:
        images.update({s:f[s][idx] for s in ['candidate','deepgyro']})
    with np.load(SECOND/'rgb'/f'{key}.npz') as f:
        images['inverse_weighted']=f['inverse_weighted'][idx]
    for j,(m,title) in enumerate(zip(methods,titles)):
        ax=axes[i,j];im=images[m];ax.imshow(im,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
        if m!='sharp':
            mse=np.square(im.astype('f8')-images['sharp']).mean()
            score=10*np.log10(255**2/mse)
            ax.text(.025,.035,f'{score:.2f} дБ',transform=ax.transAxes,color='white',
                    bbox=dict(facecolor='black',alpha=.75,pad=2,linewidth=0),fontsize=8)
        if i==0:ax.set_title(title)
        if j==0:ax.set_ylabel(f'Маршрут {key}\nКадр {frame}')
fig.savefig(HERE/'selected-cases.png',dpi=170)
plt.close(fig)
