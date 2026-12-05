from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent
D=H/'confirmation'
def read(p):return json.loads((D/p).read_text())
def main():
    data=read('results.json');opt=read('readout-results.json')
    fig,(a,b)=plt.subplots(1,2,figsize=(11.8,4.4),gridspec_kw={'width_ratios':[1.13,1]})
    names=['sensor','feedforward','threshold','simple','wrong']
    labels=['Сенсоры и RGB','Только старая и новая команда','Порог координаты','Простая yaw-кинематика','Неверное объявление']
    for k,(n,l) in enumerate(zip(names,labels)):
        r=data['pair'][n]['loss'];mu=r['mean'];lo,hi=r['interval']
        a.errorbar(mu,len(names)-k-1,xerr=[[mu-lo],[hi-mu]],color='#24658c',fmt='o',capsize=4)
    a.axvline(0,color='.55',lw=1);a.set_yticks(range(len(names)),labels[::-1]);a.set_xlabel('Уменьшение ошибки при верном пакете, px192')
    a.set_title('Фактическое положение ориентира')
    for mode,label,col in [('plan','Верный пакет','#1b6c70'),('sensor','Сенсоры и RGB','#a95322'),('feedforward','Только команды','#52698d')]:
        y=[100*r['correct']/r['n'] for r in opt['results'][mode]];b.plot(range(4),y,'o-',label=label,color=col)
    b.set_xticks(range(4),['7','15','31','384']);b.set_xlabel('Ширина полосы, нативные px');b.set_ylabel('Корректная выдача ориентира, %')
    b.set_ylim(0,100);b.set_title('Чтение будущих шумных пикселей');b.legend(frameon=False,fontsize=9,loc='best')
    for ax in [a,b]:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x' if ax==a else 'y',alpha=.17)
    fig.tight_layout();fig.savefig(H/'action-effect.png',dpi=175);plt.close(fig)
if __name__=='__main__':main()
