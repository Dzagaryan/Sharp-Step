import json
import numpy as np
import score
n=score.read(score.ROOT/'target-selection.json')['chosen']
r=score.do_probe(n)
(score.ROOT/'target-result.json').write_text(json.dumps(r,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else None)+'\n')
print('target',n,{a:z['peak_visible_error_px'] for a,z in r['arms'].items()})
