import json
import numpy as np
from bank import HERE
r=json.loads((HERE/'test/families.json').read_text())
with np.load(HERE/'test/predictions.npz') as v:
    for row in r:
        i=np.flatnonzero(v['id']==row['id'])[0];k=str(row['horizon'])+'_'
        a,b,p,h0,h1=[v[k+n][i] for n in ('policy','hold','mid','policy_hat','hold_hat')]
        e=lambda x,y:np.linalg.norm(x-y,axis=1).mean()
        common=(e(a,p)+e(b,p))/2;read=(e(a,h0)+e(b,h1))/2;wrong=(e(a,h1)+e(b,h0))/2;oracle=e((a+b)/2,p)
        np.testing.assert_allclose([common,read,wrong,common-read,common-oracle],
                                   [row[k] for k in ('blind','informed','wrong','gain','oracle_response_gain')],rtol=0,atol=1e-12)
assert len(r)==96 and len({v['id'] for v in r})==48
print('Verified',len(r),'family/horizon cells from independent saved pixel coordinates')
