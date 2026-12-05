from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,numpy as np,json
h=Path(__file__).resolve().parent
def read(n):return json.loads((h/n).read_text())
d=read('dev-result.json');s=read('scale-result.json');lights=['50','200','1000']
fig,axes=plt.subplots(1,2,figsize=(10,4.0),layout='constrained')
for j,(source,names,labels,title,stage) in enumerate([(d,['high-full-1','low-full-2'],['Native 768×432','384 area, digital 2×'],'Same RAW, same detector grid','all'),
 (s,['ordinary-1.5-9','ordinary-1.5-5','ordinary-2-9'],['1.5×, window 9','1.5×, window 5','2×, window 9'],'Ordinary 384×216 camera','live')]):
 ax=axes[j];xs=np.arange(3)
 for i,(name,label,color) in enumerate(zip(names,labels,['#315571','#ad684a','#628162'])):
  vals=[source[l]['methods'][name][stage]['small_count'][0] for l in lights]
  w=.23 if j else .29;bar=ax.bar(xs+(i-(len(names)-1)/2)*w,vals,w,label=label,color=color)
  ax.bar_label(bar,fontsize=8,padding=2)
 ax.set_xticks(xs,['50 / 20','200 / 12','1000 / 8']);ax.set_xlabel('Electrons per 8 ms / exposure (ms)')
 ax.set_ylabel(('Computed' if stage=='all' else 'Committed on time')+' small tags out of 88');ax.set_title(title,loc='left')
 ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.set_ylim(0,65)
 ax.legend(frameon=False,fontsize=8,loc='upper left')
fig.savefig(h/'sampling-and-window.png',dpi=180)
