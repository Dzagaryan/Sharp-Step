from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent
def read(k):return json.loads((HERE/k).read_text())
def main():
    d=read('fresh-audit.json');v=d['published']['contrasts'];a=read('ensemble.json')['fresh']
    fig,(p,q)=plt.subplots(1,2,figsize=(11.8,4.1),gridspec_kw={'width_ratios':[.95,1.2]})
    hs=np.array([20,30,40,55,70,90,120]);h=d['horizons']
    for component,label,color in [('effect','Разность между ветвями','#174a65'),('unexplained','Остаток после трёхосевой поправки','#b54e27')]:
        r=[h[str(n)][component] for n in hs];m=np.array([x['mean'] for x in r]);ci=np.array([x['ci'] for x in r]);p.plot(hs-20,m,'o-',lw=2,ms=4,color=color,label=label);p.fill_between(hs-20,ci[:,0],ci[:,1],color=color,alpha=.16,lw=0)
    p.axvline(35,ls=':',lw=1,color='#777');p.set(xlabel='Время относительно смены уставки, мс',ylabel='Смещение точки, px192',title='Когда расходятся три траектории');p.legend(fontsize=8,loc='upper left',frameon=False)
    vals=[v['learned_vs_ridge'],v['three_ridge_vs_ridge'],a['half']['increment'],v['learned_vs_three_ridge'],v['learned_vs_gyro_visual']]
    labs=['Пакет + обученная поправка\nк тому же ridge','Пакет + три физических коэффициента\nк тому же ridge','Пакет к смеси ridge и gyro-visual¹','Сложная поправка\nк трём коэффициентам','Вся исходная сборка\nк одному gyro-visual']
    for j,r in enumerate(vals):
        y=len(vals)-1-j;m=r['mean'];lo,hi=r['ci'];q.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt='o',color='#174a65' if lo>0 else '#88573b',capsize=3)
    q.axvline(0,c='#777',lw=1);q.set_yticks(range(len(vals)),labs[::-1],fontsize=8);q.set(xlabel='Снижение ошибки прогноза, px192',title='Добавка команды через 35 мс');q.grid(axis='x',alpha=.18)
    for ax in (p,q):ax.spines[['top','right']].set_visible(False)
    fig.text(.05,.01,'36 новых исполненных семейств Go2 PhysX. Интервалы по семействам. ¹ Диагностическое сравнение после открытия.',fontsize=8,color='#444')
    fig.tight_layout(rect=[0,.065,1,1],w_pad=2);fig.savefig(HERE/'causal-results.png',dpi=170);plt.close(fig)
if __name__=='__main__':main()
