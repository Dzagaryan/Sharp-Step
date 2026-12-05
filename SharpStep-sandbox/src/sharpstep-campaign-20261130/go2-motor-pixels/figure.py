from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
H=Path(__file__).parent
d=json.loads((H/'results.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
for h,col,off in [('20','#127b7c',-.10),('50','#bc581d',.10)]:
    w=d[h]
    for i,k in enumerate(['angular_sensor minus angular_current','pixel_sensor minus pixel_current']):
        r=w['effect'][k]['mean_epe'];v=r['mean'];lo,hi=r['ci95']
        axs[0].errorbar(v,i+off,xerr=[[v-lo],[hi-v]],fmt='o',color=col,capsize=4,lw=2,label=h+' мс' if i==0 else '')
    block=np.arange(12)
    z=np.array([v['direct_sensor_epe']-v['direct_current_epe'] for v in w['by_block'].values()])
    axs[1].plot(64+4*block+2,z,marker='o',ms=4,c=col,label=h+' мс')
axs[0].set_yticks([0,1],['По углу IMU','По измеренным\nпикселям']);axs[0].set_ylim(1.45,-.5)
axs[0].axvline(0,color='#444444',lw=.8);axs[0].axvline(.02,color='#777777',ls=':',lw=1)
axs[0].set_xlabel('Снижение ошибки, px192');axs[0].set_title('Две цели обучения',loc='left')
axs[1].axhline(0,color='#444444',lw=.8);axs[1].set_xlabel('Время короткой поездки, с');axs[1].set_ylabel('Снижение ошибки, px192');axs[1].set_title('Обучение по пикселям в 12 блоках',loc='left')
for ax in axs:ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
fig.savefig(H/'forecast.png',dpi=180)
