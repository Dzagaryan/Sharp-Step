from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).parent
f,ax=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
for j,(name,ru) in enumerate([('val','VAL'),('test','TEST')]):
 r=json.loads((D/(name+'-result.json')).read_text())
 for i,(h,color) in enumerate([('20','#117c76'),('50','#bc581d')]):
  s=r[h]['improvement'];m=s['mean'];lo,hi=s['ci95'];ax[0].errorbar(m,j+(-.10 if i==0 else .10),xerr=[[m-lo],[hi-m]],fmt='o',color=color,capsize=4,label=(h+' мс') if j==0 else '')
 t=np.sort([v['sink_vs_nominal'] for v in json.loads((D/'replay'/name/'clock.json').read_text())])
 ax[1].plot(t,np.arange(1,len(t)+1)/len(t)*100,label=ru,linewidth=2)
ax[0].axvline(0,color='#666',lw=.8);ax[0].axvline(.10,color='#777',lw=1,ls=':');ax[0].set_yticks([0,1],['VAL','TEST']);ax[0].invert_yaxis();ax[0].set_xlabel('Снижение ошибки, px192');ax[0].set_title('Измеренный будущий пиксель',loc='left')
ax[1].axhline(95,color='#777',ls=':',lw=1);ax[1].axvline(20,color='#aaa',lw=.7);ax[1].set_xlabel('От предъявления T до получения XY, мс');ax[1].set_ylabel('Доля полученных пакетов, %');ax[1].set_title('Три реальных процесса replay',loc='left')
for a in ax:a.legend(frameon=False);a.spines[['top','right']].set_visible(False)
f.savefig(D/'ipc.png',dpi=180)
