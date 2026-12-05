from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent
def main():
    a=json.loads((H/'dev/summary-final.json').read_text())['summary'];f=json.loads((H/'dev/light-probe.json').read_text())['prediction']
    labels=['Ровный','Окно','Тень','Мерцание'];keys=['uniform','window','shadow','flicker'];fig,(x,y)=plt.subplots(1,2,figsize=(10.8,4.3))
    for j,(metric,lab,color) in enumerate([('full_bound','Весь кадр','#1a686c'),('local_bound','Локальная деталь','#a24f31')]):
        z=[a[k]['absolute'][metric] for k in keys];mu=np.array([w['mean'] for w in z]);ci=np.array([w['ci'] for w in z])
        x.errorbar(np.arange(4)+(j-.5)*.16,mu,yerr=np.maximum(0,np.array([mu-ci[:,0],ci[:,1]-mu])),fmt='o',capsize=4,label=lab,color=color)
    x.axhline(.2,color='.45',ls='--',lw=1);x.set_ylabel('Добавка знания моторной ветви, дБ');x.set_xticks(range(4),labels);x.legend(frameon=False);x.set_title('Идеальный выбор экспозиции / gain')
    for n,l,c in [('fixed','Прошлые 8 мс','#346282'),('probe','Прошлый брекет','#ad7040')]:
        y.plot(range(4),[f[k][n]['mean'] for k in keys],marker='o',color=c,label=l)
    y.set_xticks(range(4),labels);y.set_ylabel('Ошибка прогноза яркой части, log(1+Y)');y.set_title('Электронное зондирование света');y.legend(frameon=False)
    for ax in [x,y]:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(H/'exposure-results.png',dpi=175)
if __name__=='__main__':main()
