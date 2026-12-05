from pathlib import Path
import json
import sys
import numpy as np
from data import HERE
phase=sys.argv[1]
with np.load(HERE/phase/'projected-points.npz') as v:
    rows=json.loads((HERE/phase/'families.json').read_text())
    assert len(rows)==len(v['id'])
    checks=[]
    for i,r in enumerate(rows):
        assert r['id']==v['id'][i] and r['horizon_ms']==v['h'][i]
        xy0,xy1,nom,blind,received=[v[k][i] for k in ('xy_policy','xy_hold','xy_nominal','xy_common','xy_received')]
        e=lambda a,b:np.linalg.norm(a-b,axis=1).mean()
        actual=(e(nom,xy0)+e(received,xy1))*.5
        common=(e(blind,xy0)+e(blind,xy1))*.5
        wrong=(e(received,xy0)+e(nom,xy1))*.5
        for val,key in [(actual,'informed'),(common,'blind'),(common-actual,'gate'),(wrong,'wrong'),(e(xy0,xy1),'separation')]:
            np.testing.assert_allclose(r[key],val,atol=1e-12,rtol=0)
        checks.append(i)
report=dict(horizons=2,families=len(rows)//2,family_horizons=len(checks),points_each=45,geometric_intervention_scope='both arms; projected static landmarks',
            values_checked=['blind','informed','wrong','separation','gate'])
(HERE/phase/'point-check.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
