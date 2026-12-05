from pathlib import Path
import numpy as np,csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
with (HERE/'test-effects.csv').open() as f:rows=list(csv.DictReader(f))
colors={'imu':'#16796c','fast':'#305d9b','stack':'#966345'};labels={'imu':'IMU','fast':'Зрительный поток','stack':'Без регистрации'}
fig,axes=plt.subplots(1,2,figsize=(8.6,3.8),layout='constrained')
for ax,key,title in zip(axes,['full','target'],['Полный RGB','Целевая область 24×24']):
    for j,m in enumerate(colors):
        r=sorted([v for v in rows if v['label']==m and v['base']=='single' and v['metric']==key],key=lambda v:int(v['dose']))
        y=np.array([float(v['mean']) for v in r]);lo=np.array([float(v['lo']) for v in r]);hi=np.array([float(v['hi']) for v in r])
        x=np.arange(len(y))+.065*(j-1);ax.errorbar(x,y,yerr=[y-lo,hi-y],color=colors[m],label=labels[m],lw=1.6,marker='o',ms=4,capsize=3)
    ax.axhline(0,color='#444444',lw=.8);ax.set_xticks(range(3),['40','200','1000']);ax.set_xlabel('Электроны на белый пиксель за 20 мс');ax.set_title(title);ax.spines[['right','top']].set_visible(False)
axes[0].set_ylabel('Изменение PSNR к одному GS20, дБ');axes[0].legend(frameon=False,fontsize=8)
fig.savefig(HERE/'illumination.png',dpi=180)
