"""Optical and geometric outcomes on the two development audit sets."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main():
    first=read(HERE/'val-results.json');second=read(HERE/'landmark-policy/validation-results.json')
    colors=read(HERE/'color-controls.json')['splits']['val']
    cheap=read(HERE/'landmark-policy/fixed-bilateral-validation.json')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8})
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.5),layout='constrained')
    for ax,data,item,extra,split in [(axes[0],first['by_method'],first['candidate'],colors['bilateral'],'15 отделённых маршрутов'),
                                      (axes[1],second['candidates'],second['candidate'],cheap,'10 старых VAL-маршрутов')]:
        for k,v in data.items():
            if v and 'psnr' in v:ax.scatter(v['psnr']['mean'],v['epe']['mean'],s=13,c='#aeb8bc',alpha=.65)
        points=[('Photon',data['photon'],'#384045',(-34,7)),('Специалист',data['candidate'],'#a0482a',(5,-11)),
                ('По TRAIN',data[item],'#2a6583',(-25,14))]
        for label,v,c,xy in points+ [('Цвет bilateral',{'psnr':extra['psnr'],'epe':{'mean':0}},'#1b875b',(4,4))]:
            x,y=v['psnr']['mean'],v['epe']['mean'];ax.scatter(x,y,c=c,s=42,zorder=4)
            ax.annotate(label,(x,y),xytext=xy,textcoords='offset points',color=c,fontsize=8)
        ax.axvline(-.1,ls=':',color='#555555');ax.axhline(.02,ls='--',color='#555555')
        ax.axhline(0,lw=.6,color='#bbbbbb')
        ax.set(title=split,xlabel='Изменение полного PSNR к Photon, дБ',ylabel='Выигрыш конечной EPE, px192')
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.13);ax.set_ylim(-.075,.048)
    fig.savefig(HERE/'validation-tradeoff.png',dpi=175);plt.close(fig)
if __name__=='__main__':main()
