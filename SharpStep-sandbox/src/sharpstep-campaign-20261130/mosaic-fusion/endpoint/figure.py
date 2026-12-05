"""Physical sensor-window timing compared with actual 12D acceptance and own-image accuracy."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
D=Path(__file__).resolve().parent
def run():
    report=json.loads((D/'strict-report.json').read_text())
    rows={(r['light'],r['readout'],r['mode']):r for r in report['groups']}
    modes=['mhc','base','full','dual'];x=np.arange(len(modes))
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.2),sharey=True,layout='constrained')
    for axis,light in zip(ax,(50,1000)):
        for adc,color,marker in [(2,'#167a78','o'),(14,'#bb512a','s')]:
            y=[100*rows[light,adc,m]['fresh'] for m in modes]
            axis.plot(x,y,color=color,marker=marker,lw=2,label=f'Считывание {adc} мс')
        axis.axhline(95,color='#777777',ls='--',lw=1,label='Цель 95%')
        axis.set(xticks=x,xticklabels=['MHC','CFA','Полная','Две\nревизии'],ylim=(-4,105),title=('50 e⁻ / 20 мс' if light==50 else '1000 e⁻ / 8 мс'))
        axis.spines[['top','right']].set_visible(False);axis.grid(axis='y',color='0.90',lw=.6)
    ax[0].set_ylabel('Кадры с собственным 12D-действием к 33,33 мс, %')
    ax[1].legend(frameon=False,loc='upper right',fontsize=8)
    fig.savefig(D/'fresh-actions.png',dpi=180)
if __name__=='__main__':run()
