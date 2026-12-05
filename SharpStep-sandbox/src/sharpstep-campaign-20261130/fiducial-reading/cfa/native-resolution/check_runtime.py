from pathlib import Path
import sys,json,numpy as np,cv2
from inventory384 import Inventory384
HERE=Path(__file__).resolve().parent;ROOT=HERE/'independent'
def read(p):return json.loads(p.read_text())
cv2.setNumThreads(1)
sid=read(ROOT/'multi-completed.json')['session']
rows=read(ROOT/'multi-receipts'/(sid+'-events.json'))['records']
n=0;objects=0
for r in rows:
    if r['mode']!='ordinary-1.5-multi':continue
    cam=Inventory384();l=r['light'];ms={200:12,1000:8}[l]
    with np.load(ROOT/'images'/r['clip']/'obs.npz') as z:
        for raw,t,e in zip(z['raw'+str(l)],z['centers'],r['events']):
            rr=cam.process(raw,t,l,ms);assert rr==e['outputs'],(r['clip'],l,e['slot'])
            n+=1;objects+=len(rr)
assert n==480 and 'torch' not in sys.modules
(HERE/'runtime-check.json').write_text(json.dumps(dict(reports=n,objects=objects,exact=True,torch_loaded=False),indent=2)+'\n')
