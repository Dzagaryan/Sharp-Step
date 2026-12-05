from signals import H,read
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
x=np.array([20,55,100,160]);s=read(H/'results.json')['strata']['grandtour/5/onspeed']
fig,axes=plt.subplots(1,2,figsize=(8,3.55),constrained_layout=True)
for ax,k,unit in zip(axes,[0,3],['Снижение ошибки переноса, мм','Снижение ошибки луча на 1 м, px192']):
 for name,color,label in [('all','#194e72','Все окна'),('any','#b15027','После изменения уставки')]:
  r=s[name]['gains']['current'];m=np.array(r['sensor_minus_method'])[:,k];ci=np.array(r['ci'])[:,:,k]
  ax.fill_between(x,*ci,color=color,alpha=.16,linewidth=0);ax.plot(x,m,'o-',label=label,color=color,markersize=4,lw=1.6)
 ax.axhline(0,color='#888',lw=.8);ax.set_xticks(x);ax.set_xlabel('Горизонт от отсечки, мс');ax.set_ylabel(unit);ax.spines[['top','right']].set_visible(False)
axes[0].legend(frameon=False,fontsize=8,loc='upper left');fig.savefig(H/'grandtour-gain.png',dpi=180)
