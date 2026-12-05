"""Figure for the eight prospective starts. Error bars are route-paired 95% t intervals."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
stats=json.loads((here.parent/'four-stage-rates-live-slowall-v1/summary.json').read_text())['phases']
arms=['0/B-slowall','1/B-slowall','0/V-slowall','1/V-slowall']
labels=['Б без ожидания, фаза 0','Б без ожидания, полпериода',
        'В со свежими данными, фаза 0','В со свежими данными, полпериода']
colors=['#166678','#166678','#a34320','#a34320']
fig,axes=plt.subplots(1,3,figsize=(13.5,3.95),sharey=True)
for ax,key,title,threshold in zip(axes,['ready_gain','motor_gain','psnr'],
        ['Выигрыш до RGB, мс','Выигрыш до привода, мс','Разность PSNR, дБ'],[5,5,-.10]):
    ax.axvline(0,color='#919a9e',linewidth=.8)
    ax.axvline(threshold,color='#53602d',linestyle='--',linewidth=1.3)
    for pos,arm in enumerate(arms):
        v=stats[arm]['intervals'][key];m=v['mean']
        ax.errorbar(m,pos,xerr=[[m-v['lo']],[v['hi']-m]],fmt='o',color=colors[pos],capsize=4,markersize=6)
    ax.set_title(title,fontsize=12,loc='left',pad=11)
    ax.set_ylim(3.5,-.5);ax.grid(axis='y',color='#e9e9e9')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=7,labelsize=9.5)
    ax.set_axisbelow(True)
axes[0].set_yticks(range(4),labels)
fig.suptitle('Только команды против двух режимов с датчиками',x=.035,y=.98,ha='left',fontsize=17,weight='bold')
fig.text(.035,.85,'Go2 в симуляторе  ·  10 / 20 / 10 Гц  ·  доставка всех каналов 20 мс  ·  четыре новых старта на фазу',fontsize=10.5)
fig.text(.035,.035,'Точки показывают средние парные разности, отрезки — 95% ДИ. Порог 5 мс или −0,10 дБ отмечен пунктиром. Правее — лучше для команд.',fontsize=9)
fig.subplots_adjust(left=.205,right=.985,bottom=.19,top=.69,wspace=.17)
fig.savefig(here/'slow-sensors.png',dpi=180,bbox_inches='tight',pad_inches=.19)
