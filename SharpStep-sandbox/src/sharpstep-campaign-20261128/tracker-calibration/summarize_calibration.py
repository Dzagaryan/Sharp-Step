"""Pair routes, report component failures and sampling sensitivity of end-point estimates."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
CAUSES=('forward','backward','cycle','drift','retained')


def stats(rows):
    n=sum(r['n'] for r in rows)
    return dict(n=int(n),epe=sum(r['sum_epe'] for r in rows)/n,
                **{k:100*sum(r[k] for r in rows)/n for k in CAUSES})


def paired(arr):
    n=len(arr)
    avg=np.mean(arr)
    se=np.std(arr,ddof=1)/np.sqrt(n)
    h=se*t.ppf(.975,n-1)
    return dict(mean=float(avg),ci95=[float(avg-h),float(avg+h)],wins=int((arr>0).sum()),
                mde_80=float(se*(t.ppf(.975,n-1)+t.ppf(.80,n-1))))


def main():
    routes=[json.loads(p.read_text())['windows'] for p in sorted((HERE/'routes').glob('*.json'))]
    assert len(routes)==15 and all(len(r)==3 for r in routes)
    all_windows=sum(routes,[])
    result=dict(geometry={},groups={},bands={},contrasts={},translation={})
    for k in ('projection_px','depth_m','stable_depth_m'):
        result['geometry'][k]=dict(max=max(w[k]['max'] for w in all_windows if w[k]),
                                   maximum_window_q95=max(w[k]['q95'] for w in all_windows if w[k]))
    result['geometry']['visible']=sum(r['corners'] for r in all_windows)
    result['geometry']['stable']=sum(r['stable'] for r in all_windows)
    for name in all_windows[0]['band']:
        result['bands'][name]=float(np.mean([np.mean([w['band'][name] for w in route]) for route in routes]))
    method_sets={}
    for group in ('all','stable','other'):
        methods={}
        for key in all_windows[0]['tracks']:
            result_rows=[stats([w['tracks'][key][group] for w in route]) for route in routes]
            methods[key]={k:np.array([r[k] for r in result_rows]) for k in ('epe',*CAUSES)}
        result['groups'][group]={k:{m:v.mean() for m,v in scores.items()} for k,scores in methods.items()}
        method_sets[group]=methods
    for kind in ('lk','dis'):
        for candidate,ctrl in [('sharp','raw'),('sharp_smooth','sharp'),('sharp_aperture','sharp'),('sharp_aperture','raw'),
                ('sharp_smooth','raw_smooth'),('raw_smooth','raw'),('clean_c','raw'),('clean_c_smooth','raw_smooth')]:
            for group in ('all','stable','other'):
                a=method_sets[group][kind+'/'+candidate]
                b=method_sets[group][kind+'/'+ctrl]
                result['contrasts'][f'{group}/{kind}/{candidate}-{ctrl}']=dict(
                    epe=paired(b['epe']-a['epe']),retention=paired(a['retained']-b['retained']))
    for name in ('raw','sharp','clean_c','raw_smooth','sharp_smooth','sharp_aperture'):
        a=method_sets['all']['dis/'+name];b=method_sets['all']['lk/'+name]
        result['contrasts']['all/dis-lk/'+name]=dict(epe=paired(b['epe']-a['epe']),retention=paired(a['retained']-b['retained']))
    trans=json.loads((HERE/'translation-results.json').read_text())
    for texture in ('analytic','recorded'):
        for width in (.35,1.,4.,8.):
            rows=[r for r in trans if r['texture']==texture and np.isclose(abs(r['delta'][0]),width)]
            result['translation'][f'{texture}/{width}']={k:stats([r['methods'][k] for r in rows]) for k in ('lk','dis')}
    result['translation_injection_max_deviation']=max(abs(r['injection_px192']-.02) for r in trans)
    result['oracle_max_native']=max(r['oracle_max_native'] for r in trans)
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
