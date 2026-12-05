from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
a=json.loads((HERE/'results.json').read_text())['levels']
fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
x=np.arange(3)
light=('50','200','1000')
for offset,state,label,color in [(-.18,'motion_noisy','Камера движется','#385982'),(.18,'still_noisy','Камера неподвижна\nвнутри выдержки','#df9e49')]:
    rows=[a[l]['compact_advantage']['bm'][state] for l in light]
    y=np.array([v['mean'] for v in rows]);ci=np.array([v['ci'] for v in rows])
    axes[0].bar(x+offset,y,.33,yerr=np.stack((y-ci[:,0],ci[:,1]-y)),capsize=3,label=label,color=color)
axes[0].axhline(0,color='#444444',lw=.8);axes[0].legend(frameon=False,fontsize=9);axes[0].set_ylabel('Преимущество сети над BM3D + 4 кадра, дБ')
axes[0].set_title('15 маршрутов с сильным соперником',fontsize=12)
bottom=np.zeros(3)
for field,label,color in [('mse_still_clean','Резкий бесшумный Bayer','#778797'),('mse_noise_allocation','Электронный шум','#d9a051'),('mse_blur_allocation','Движение внутри выдержки','#486c8f')]:
    y=np.array([a[l]['methods']['compact'][field]['mean'] for l in light])
    axes[1].bar(x,y,.58,bottom=bottom,color=color,label=label);bottom+=y
axes[1].set_ylabel('MSE полного линейного RGB, код²');axes[1].legend(frameon=False,fontsize=9);axes[1].set_title('30 маршрутов, одна и та же компактная сеть',fontsize=12)
for ax in axes:
    ax.set_xticks(x,['50 / 20','200 / 12','1000 / 8']);ax.set_xlabel('Электроны за 8 мс / выдержка, мс')
    ax.spines[['right','top']].set_visible(False)
for extension in ('png','pdf'):
    fig.savefig(HERE/('blur-attribution.'+extension),dpi=185,facecolor='white')
plt.close(fig)
