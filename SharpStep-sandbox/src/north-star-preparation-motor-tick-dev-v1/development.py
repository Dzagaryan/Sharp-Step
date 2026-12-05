"""До новых проб — полные прежние ADC и фактические моторные часы."""
import json
from pathlib import Path
from roi import band,filter_rgb_exact,detect,marker
import numpy as np,cv2
H=Path(__file__).resolve().parent
cv2.setNumThreads(1);out=[]
for path in sorted((H.parent/'north-star-wide-adc-servo-integration-dev-v1/cases').glob('*-base8')):
    e=json.loads((path/'events.json').read_text());fs=e['frames'];acts=e['acts'];data=np.load(path/'vision/frames.npz');raw=data['raw'];rgb=data['enhanced']
    counts=dict(raw=0,render=0,full=0,exact=0,permitted=0,disagreement=0)
    for i in range(60):
        a=next(z for z in acts if z['selected']==i);prev=acts[a['tick']-1]['poll_host']
        for key,col in [('raw','post_started'),('render','rendered_host'),('full','ready_host')]:counts[key]+=int(fs[i][col]<=prev)
        l=int(np.clip((i*37+53)%330,0,328));r=l+56;patch=band(raw[i],fs[i]['white'],l,r);assert np.array_equal(patch,rgb[i,:,l:r]);counts['exact']+=1
        local=detect(patch,l);truth=marker(rgb[i])
        if local:
            counts['permitted']+=1;counts['disagreement']+=int(not np.allclose(local,truth,rtol=0,atol=1e-8)) if truth else 1
    out.append(dict(route=path.name,**counts))
(H/'development.json').write_text(json.dumps(out,indent=2)+'\n')
