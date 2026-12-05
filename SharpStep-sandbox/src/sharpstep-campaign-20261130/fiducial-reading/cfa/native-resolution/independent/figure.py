from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
h=Path(__file__).resolve().parent
def read(n):return json.loads((h/n).read_text())
d=read('results.json')['levels'];m=read('multi-results.json')
fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
names=['ordinary-1.5-9','ordinary-2-9','ordinary-1.5-5','ordinary-3-9']
labels=['1.5× / 9','2× / 9','1.5× / 5','3× / 9']
colors=['#8495a0','#407e7d','#ab583c','#8c7848']
for i,(l,ax) in enumerate(zip(['200','1000'],axes)):
 for j,(nm,lb,col) in enumerate(zip(names,labels,colors)):
  s=d[l]['methods'][nm]
  val=100*s['live']['small_rate'];ax.bar(j,val,color=col,width=.74);ax.text(j,val+.7,f'{val:.1f}',ha='center',fontsize=9)
 ax.set_xticks(np.arange(len(names)),labels);ax.set_ylim(0,100);ax.set_title(f'{l} electrons / '+('12 ms' if l=='200' else '8 ms'),loc='left')
 ax.set_ylabel('Small ID + valid corners committed on time (%)');ax.set_xlabel('OpenCV scale / threshold window (px)')
 ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('Independent native Go2 worlds · 384×216 RGGB12 and signed inventory',fontsize=14)
fig.savefig(h/'independent-results.png',dpi=180)
