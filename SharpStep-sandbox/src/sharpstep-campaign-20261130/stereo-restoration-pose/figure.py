"""Independent route bootstrap and separately reconstructed pose components."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'test-results.json').read_text())
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(9.0,3.65))
for ax,key,label in zip(axes,('rotation_deg','translation_mm'),('Поворот, градусы','Перенос, мм')):
    for name,off,c,marker,title in [('own',-.10,'#1d5c71','o','Собственные ориентиры'),('fixed',.10,'#a75431','s','Общие ориентиры GS8')]:
        vals=[data[str(l)][name]['comparisons']['strongest_classical'][key] for l in (50,200,1000)]
        y=np.array([v['gain'] for v in vals]);lo,hi=np.array([v['ci'] for v in vals]).T
        ax.errorbar(np.arange(3)+off,y,yerr=np.stack([y-lo,hi-y]),fmt=marker,color=c,capsize=4,ms=5,label=title)
    ax.axhline(0,color='#333333',lw=.8)
    ax.grid(axis='y',alpha=.2)
    ax.set_xticks(range(3),['50','200','1000'])
    ax.set_xlabel('Электроны за 8 мс');ax.set_ylabel(label)
axes[0].legend(frameon=False,fontsize=8)
fig.suptitle('Насколько сеть уменьшила ошибку позы против сильнейшего классического способа',fontsize=11)
fig.text(.5,.022,'30 миров Go2 PhysX  ·  60 стереоокон  ·  положительные значения означают выигрыш сети  ·  95% ДИ по мирам',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.065,1,.94))
fig.savefig(HERE/'pose-comparison.png',dpi=180)
