import json,numpy as np,matplotlib
from pathlib import Path
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).parent
go=H.parent/'go2-early-pixel-ipc/residual/routed/test-result.json';g=json.loads(go.read_text())['scores']['50']['improvement']
z=json.loads((H/'results.json').read_text());s=json.loads((H/'sift-results.json').read_text());c=z['groups']['central'];series=[(g,'Go2-W, условный выход'),(c['paired']['ordinary'],'ANYmal, центральные строки'),(c['full_paired'],'ANYmal, полные измерения ног'),(s['groups']['central']['gain'],'ANYmal, независимые SIFT')]
f,a=plt.subplots(figsize=(8,3.8),layout='constrained')
for i,(r,name) in enumerate(series):
 m=r['mean'];lo,hi=r['ci95'];a.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='o',color='#b95b28' if i==0 else '#177a78',capsize=4,lw=2)
a.axvline(0,color='#777777',lw=1);a.axvline(.10,color='#777777',lw=.8,ls=':')
a.set_yticks(range(len(series)),[n for r,n in series]);a.invert_yaxis();a.set_xlabel('Снижение ошибки измеренной координаты, px192');a.set_title('Прогноз за 50 мс на двух разных платформах',loc='left')
a.spines[['top','right']].set_visible(False);f.savefig(H/'transfer.png',dpi=180)
