from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
H=Path(__file__).parent
d=json.loads((H/'results.json').read_text());nat=json.loads((H/'native/result.json').read_text());f=json.loads((H/'FROZEN.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(10.5,4.7),layout='constrained')
r=f['radius'];base=f['baseline']
entries=[(d['absolute'][k],s) for k,s in [(f'base_sensor_{r}','Уточнение по пикселям'),(f'{base}_{r}','Прогноз угла'),(f'base_current_{r}','Пиксели + уставки'),(base+'_12','Широкий NCC'),('wide_lk','Широкий LK')]]+[(nat['absolute'],'Непрерывный LK 100 Гц')]
for i,(v,s) in enumerate(entries):
    a=v['correct']['mean'];e=v['false']['mean']
    axs[0].barh(i,a,color='#258078',height=.57);axs[0].barh(i,e,left=a,color='#be6236',height=.57)
axs[0].set_yticks(range(len(entries)),[s for v,s in entries]);axs[0].invert_yaxis();axs[0].set_xlim(0,100);axs[0].set_xlabel('Подтверждённые ориентиры, %');axs[0].set_title('Правильный / ложный ответ',loc='left')
items=[('base','Штатная отсечка'),('guard10','Датчики старше 10 мс'),('guard20','Датчики старше 20 мс'),('motor20','Поздняя уставка 20 мс'),('no_legs','Без измеренных ног'),('no_legs_accel','Без ног и акселерометра')]
for i,(k,s) in enumerate(items):
    e=d['robustness'][k]['improvement'];m=e['mean'];lo,hi=e['ci95'];axs[1].errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='o',color='#258078',capsize=3)
axs[1].set_yticks(range(len(items)),[s for k,s in items]);axs[1].invert_yaxis();axs[1].axvline(0,color='#444444',lw=.8);axs[1].set_xlabel('Снижение ранней ошибки, px192');axs[1].set_title('Доступные датчики и их время',loc='left')
for ax in axs:ax.spines[['top','right']].set_visible(False)
fig.savefig(H/'consumer.png',dpi=180)
