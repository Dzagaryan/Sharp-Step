from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
h=Path(__file__).resolve().parent
def read(n):return json.loads((h/n).read_text())
d=read('dev-data.json')['50']['methods'];g=read('mechanism.json')['summary'];s=read('dev-split-paired.json')['50']
colors=['#23637f','#ae593c'];fig,axs=plt.subplots(1,3,figsize=(11.2,3.8),layout='constrained')
axes=[(['PSNR, dB'],[[d['prehead']['psnr']],[d['cfa']['psnr']]],'Full RGB',(22,30)),(['Quad found','ID at true\ncorners'],[[g[m]['quad'],g[m]['hard']] for m in ['prehead','cfa']],'Where identification fails',(0,120)),(['Computed','In time'],[[s['all']['methods'][m]['counts'][1],s['live']['methods'][m]['counts'][1]] for m in ['split_classic','split_cfa']],'Identical proposals',(0,50))]
for i,(ax,(names,rows,title,ylim)) in enumerate(zip(axs,axes)):
    xs=np.arange(len(names));width=.32
    for j,(row,label,color) in enumerate(zip(rows,['Classical history','CFA compact'],colors)):
        bars=ax.bar(xs+(j-.5)*width,row,width,label=label,color=color)
        ax.bar_label(bars,fmt='%.2f' if i==0 else '%d',padding=3,fontsize=9)
    ax.set_xticks(xs,names);ax.set_ylim(ylim);ax.set_title(title,loc='left',size=12)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    if i:ax.set_ylabel('Targets out of 120')
fig.suptitle('RGGB12 inventory development · 50 electrons per 8 ms · 20 ms exposure',fontsize=14)
axs[0].legend(loc='lower left',frameon=False,fontsize=9)
fig.savefig(h/'functional-result.png',dpi=180)
