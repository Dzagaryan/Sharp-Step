import json
import numpy as np
from modules import HERE,ARMS,write

def run():
    data=[json.loads(p.read_text()) for p in (HERE/'results/calibration').glob('*.json')]
    small=[r for r in data if r['window']!=6]
    assert len(data)==42 and len(small)==36
    tab={}
    for l in [50,1000]:
        for a in ARMS:
            s=[x['light'][str(l)][a]['strong'] for x in small]
            tab[f'{l}-{a}']=[float(np.mean([z['errors']['0.0'] for z in s])),sum(z['ok'] for z in s)]
    light,head=min([(l,a) for l in [50,1000] for a in ARMS[3:]],key=lambda k:tab[f'{k[0]}-{k[1]}'][0])
    raw=tab[f'{light}-raw'];best=tab[f'{light}-{head}']
    selected=head if best[0]<=raw[0]-.01 and best[1]>=raw[1] else 'raw'
    write(HERE/'selection.json',dict(light=light,head=head,deploy=selected,short=tab))
if __name__=='__main__':run()
