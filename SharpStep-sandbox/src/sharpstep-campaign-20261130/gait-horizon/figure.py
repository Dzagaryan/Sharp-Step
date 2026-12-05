from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent
def read(p):return json.loads((H/p).read_text())
profile=read('impact-profile.json');base=read('results.json')['grandtour']['rolling']['contrast'];a=read('causal-event/paired.json')
fig,axs=plt.subplots(1,2,figsize=(10.5,4.1),gridspec_kw={'width_ratios':[1.1,1]},layout='constrained')
ax=axs[0];edge=np.array(profile['signed_bins_s'])*1000;x=(edge[1:]+edge[:-1])/2
q=profile['within_slot_rotational_spread_degrees'];y=np.array([v['mean'] for v in q])*1000
band=np.array([v['interval'] for v in q])*1000
ax.fill_between(x,*band.T,color='#bfe2e3');ax.plot(x,y,'o-',ms=3,color='#17686c')
ax.axhline(0,lw=.9,color='#555');ax.axvline(0,lw=.9,color='#999',ls='--');ax.set(xlabel='Время относительно ближайшей постановки лапы, мс',ylabel='Отклонение от среднего в слоте, 10⁻³ °',title='Смаз вблизи зарегистрированного контакта')
ax=axs[1];v=[base['phase~strong'][0],a['B~base_rolling'],a['true_event~base'],base['oracle~strong'][0]]
labels=['Общий прогноз ног','Специализация на касании','Точное будущее касание','Идеальное расписание']
for i,z in enumerate(v):
    y=z['mean']*1000;lo,hi=np.array(z['interval'])*1000
    ax.errorbar(y,i,xerr=[[y-lo],[hi-y]],fmt='o',ms=7,color=['#5a6771','#17686c','#9d6729','#79717e'][i],capsize=3)
ax.axvline(0,lw=.9,color='#555');ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set(xlabel='Снижение ошибки к общей быстрой IMU, 10⁻³ °',title='Два худших кадра шестикадровой серии')
for ax in axs:
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.13);ax.tick_params(labelsize=8);ax.title.set_fontsize(10)
fig.savefig(H/'contact-and-shutter.png',dpi=180)
