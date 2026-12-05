from analysis_reg import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
s=read(D/'confirm/summary.json');v=read(D/'val-summary.json');o=read(D/'previous-45-factorized.json')
fig,axes=plt.subplots(1,3,figsize=(11.4,3.8))
def intervals(ax,names,vals,fmt):
    for i,r in enumerate(vals):
        m,lo,hi=r[:3];ax.errorbar(m,len(vals)-1-i,xerr=[[m-lo],[hi-m]],fmt='o',ms=5,capsize=3,color=['#466479','#388878','#a35e3a','#755173'][i%4])
    ax.axvline(0,color='#777777',lw=.8);ax.set_yticks(range(len(vals)),names[::-1]);ax.set_ylim(-.6,len(vals)-.4);ax.set_xlabel(fmt);ax.grid(axis='x',alpha=.15)
a,b,c=axes
a.set_title('Прежняя истинная геометрия\n45 миров, одинаковый solver')
intervals(a,['При настройке №9','При настройке №2','Смена настройки¹'],[o['true9 vs dis9']['epe'],o['true2 vs dis2']['epe'],o['true2 vs true9']['epe']],'Уменьшение EPE, px192')
b.set_title('Новые нативные миры\nстатическая сцена, 30 стартов')
intervals(b,['К регистрации RGB','К прямому Farnebäck','К плоскости 4 м'],[s['comparisons'][k]['epe'] for k in ('sweep vs rgb-past','sweep vs half-direct','sweep vs fixed4')],'Уменьшение EPE, px192')
c.set_title('Парные заслонения, 15 миров\nпоиск глубины к регистрации RGB')
p=s['panel_contrasts'];key='sweep vs rgb-past';names=['Статичная панель','Движущаяся панель','Видимый фон²']
intervals(c,names,[p['0'][key]['panel']['epe']['values'],p['1'][key]['panel']['epe']['values'],p['1'][key]['background']['epe']['values']],'Уменьшение EPE, px192')
fig.subplots_adjust(left=.14,right=.99,top=.81,bottom=.23,wspace=1.12)
fig.text(.01,.025,'¹ При одной и той же точной геометрии, №2 к №9.    ² Видимый во всех кадрах окна фон при движущейся панели. Интервалы пересэмплируют целые миры.',fontsize=7.4)
fig.savefig(D/'history-results.pdf',bbox_inches='tight');fig.savefig(D/'history-results.png',dpi=180,bbox_inches='tight')
