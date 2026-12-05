from pathlib import Path
import json
import numpy as np
from scipy.stats import t
h=Path(__file__).resolve().parent
def r(p):return json.loads(p.read_text())
out=r(h/'results.json');stock=r(h/'stock.json');main=r(h.parent/'results.json')
agg={}
groups=['turn-01','turn-02','turn-03']
for subset,role in [('all','all'),('panel','panel')]:
    rows=out['cases'];agg[subset]={}
    for arm,label in [('F8','photon8'),('S','S'),('P','P')]:
        mm={}
        for method in ['original_LK','local_affine']:
            x={f:float(np.mean([z[arm+'_'+method][subset]['epe'] for n,z in rows.items() if n.startswith(f)])) for f in groups}
            ret={f:float(np.mean([z[arm+'_'+method][subset]['retention'] for n,z in rows.items() if n.startswith(f)])) for f in groups}
            v=main['groups'][role]['methods'][label+'_'+method]
            np.testing.assert_allclose(v['epe']['mean'],np.mean(list(x.values())),rtol=0,atol=1e-12)
            np.testing.assert_allclose(v['retention']['mean'],np.mean(list(ret.values())),rtol=0,atol=1e-12)
            mm[method]=[x[f] for f in groups]
        gain=np.array(mm['original_LK'])-np.array(mm['local_affine']);m=gain.mean();w=t.ppf(.975,2)*gain.std(ddof=1)/np.sqrt(3)
        orig=main['groups'][role]['pairs'][label+'_local_affine vs '+label+'_original_LK']['epe']
        np.testing.assert_allclose(orig['interval'],[m-w,m+w],atol=1e-9,rtol=0)
        agg[subset][arm]=dict(values=mm,gain=float(m),t95=[float(m-w),float(m+w)])
(h/'aggregate-crosscheck.json').write_text(json.dumps(agg,indent=1,sort_keys=True)+'\n')
