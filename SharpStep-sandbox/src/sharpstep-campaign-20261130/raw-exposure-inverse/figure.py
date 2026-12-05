"""Mechanism and reconstruction of Bayer exposure integrals."""
from selection import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
v=read(D/'val-summary.json')
t=read(D/'test-summary.json')
names=('instant','visual','gyro','command','legs','oracle')
labels=('Мгновенный','Два кадра','Гироскоп','Гироскоп + команда','Гироскоп + ноги','Поза и глубина')
fig,(a,b,c)=plt.subplots(1,3,figsize=(11.2,3.8),gridspec_kw={'width_ratios':[1.45,1.1,1.1]})
colors=['#89949c','#657d89','#35769a','#337891','#427e91','#a65d30']
a.barh(range(len(names)),[v['geometry_mean'][k][1] for k in names],color=colors,height=.61);a.set_yticks(range(len(labels)),labels);a.invert_yaxis();a.set_xlabel('MSE в CFA, уровни 8 бит²');a.set_title('Предсказание чистого фотосайта\n10 валидационных миров')
pairs=['inertial:visual','oracle:visual','bothoracle:oracle'];ys=[2,1,0];labs=['Команда к двум кадрам¹','Поза к двум кадрам¹','Точная регистрация²']
for ax,metric,title in ((b,'db','Прибавка полного PSNR, дБ'),(c,'epe','Уменьшение EPE, px192')):
    for y,p,col in zip(ys,pairs,('#337891','#a65d30','#653d52')):
        mu,lo,hi,_=t['paired']['four'][p]['metrics'][metric]
        ax.errorbar(mu,y,xerr=[[mu-lo],[hi-mu]],fmt='o',ms=5,color=col,capsize=3)
    ax.axvline(0,c='#7a7a7a',lw=.8);ax.set_ylim(-.5,2.5);ax.set_yticks(ys,labs if ax==b else []);ax.set_xlabel(title);ax.set_title('Совместная инверсия 4 RAW\n45 отложенных миров')
for ax in (a,b,c):ax.xaxis.grid(True,alpha=.17);ax.set_axisbelow(True)
fig.subplots_adjust(left=.16,right=.99,top=.85,bottom=.22,wspace=.95)
fig.text(.01,.02,'¹ Меняется ход внутри экспозиции; регистрация прошлых кадров одинакова.   ² Дополнительно открыты реальные позы, глубины и маска видимости между кадрами.',fontsize=7.6)
fig.savefig(D/'mechanism.png',dpi=180,bbox_inches='tight');fig.savefig(D/'mechanism.pdf',bbox_inches='tight')
