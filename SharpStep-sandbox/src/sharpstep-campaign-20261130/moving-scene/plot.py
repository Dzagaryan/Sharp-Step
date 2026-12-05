from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
result = json.loads((HERE/'results.json').read_text())['results']
fig = plt.figure(figsize=(11.5,6.1),layout='constrained')
gs = fig.add_gridspec(2,3,height_ratios=[1,1.02])
with np.load(HERE/'captures/0001/38.npz') as data:
    for i,(scenario,frame,label) in enumerate(((0,0,'Первый кадр пары'),(0,9,'Неподвижная цель, кадр 10'),(1,9,'Движущаяся цель, кадр 10'))):
        ax = fig.add_subplot(gs[0,i]); y = data[f'sharp_{scenario}'][frame]/255
        encoded = np.where(y <= .0031308,12.92*y,1.055*y**(1/2.4)-.055)
        ax.imshow(np.clip(encoded,0,1)); ax.contour(data[f'ids_{scenario}'][frame]==5,[.5],colors='#ff7940',linewidths=.8)
        ax.set_title(label,fontsize=11); ax.set_axis_off()
regions = [('full','Весь кадр'),('moving_object','Поверхность цели'),('newly_visible','Открывшийся фон')]
for i,(region,title) in enumerate(regions):
    ax = fig.add_subplot(gs[1,i])
    for scenario,name,col,off in (('fixed','Неподвижная','#375a9e',-.075),('moving','Движущаяся','#aa4828',.075)):
        vals = [result[l][scenario]['gains']['mosaic_vs_base'][region] for l in ('50','200','1000')]
        means = np.array([v['mean'] for v in vals]); ci = np.array([v['ci'] for v in vals]).T
        ax.errorbar(np.arange(3)+off, means, yerr=np.vstack([means-ci[0],ci[1]-means]), label=name, color=col, fmt='o',capsize=3)
    ax.axhline(0,color='#545454',lw=.8); ax.set_xticks(range(3),['50','200','1000']); ax.set_xlabel('Электроны белого за 8 мс')
    ax.set_ylim(-.26,.33);ax.set_title(title,fontsize=11);ax.grid(axis='y',alpha=.2)
    if i == 0:
        ax.set_ylabel('Прибавка коррекции CFA, дБ');ax.legend(frameon=False,fontsize=8)
fig.savefig(HERE/'motion-and-visibility.png',dpi=180)
