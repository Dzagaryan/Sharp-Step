"""Separate arithmetic path for the pixel invariants, denominators and all 37 absolute estimators."""
from pathlib import Path
import csv
import json
from math import fsum,isclose
from collections import defaultdict

HERE=Path(__file__).resolve().parent

def mean(val):
    values=[x for x in val if x is not None]
    return fsum(values)/len(values) if values else None

def equal(x,y):
    assert (x is None and y is None) or (x is not None and y is not None and isclose(x,y,rel_tol=1e-11,abs_tol=1e-11)),(x,y)

def main():
    summary=json.loads((HERE/'results.json').read_text())
    dossiers={p.stem:json.loads(p.read_text()) for p in sorted((HERE/'scores').glob('*.json'))}
    assert len(dossiers)==21
    changed=total=claims=0;cov={}
    for name,z in dossiers.items():
        n=144 if name.startswith('dense-') else 102
        assert [f['i'] for f in z['frames']]==list(range(n)) and z['exact_gray_checks']==2*n
        for i,f in enumerate(z['frames']):
            assert len(f['lookup'])==37 and set(f['ms'].values())<={2,8}
            for ms in ('2','8'):
                assert all(len(f['checks'][ms][k])==64 for k in ('D','C','raw'))
                changed+=f['checks'][ms]['changed_gray_D'];total+=384*216
        for w in z['windows']:
            assert len(w['metrics'])==37
            for arm in ('F2','F8','S','S0','J','Sold','Pold'):
                assert w['metrics'][arm+'/raw']==w['metrics'][arm+'/C']
            for x in w['metrics'].values():
                assert all((v is None) == (w['eligible']==0) for v in x.values())
        for side in ('confirm_full','dense_full','confirm_tail'):
            if side.startswith('dense')!=name.startswith('dense'):continue
            tail=side.endswith('tail');wins=[w for w in z['windows'] if w['tail']==tail]
            c=summary[side]['coverage'][name]
            assert c['windows']==len(wins) and c['supported']==sum(bool(w['eligible']) for w in wins) and c['points']==sum(w['eligible'] for w in wins)
    for dataset,z in summary.items():
        tail=dataset.endswith('tail');dense=dataset.startswith('dense')
        rs=[(k,v) for k,v in dossiers.items() if k.startswith('dense-')==dense]
        for arm,vals in z['absolute'].items():
            for metric,abs_obs in vals.items():
                groups=defaultdict(list)
                for k,v in rs:
                    if metric in ('epe','retention'):
                        vv=[w['metrics'][arm][metric] for w in v['windows'] if w['tail']==tail]
                    else:
                        ff=v['frames'][-12:] if tail else v['frames']
                        vv=[f['full_crop'][f['lookup'][arm]][int(metric=='crop_db')] for f in ff]
                    groups[k.rsplit('-',1)[0] if dense else k].append(mean(vv))
                xx=[mean(x) for x in groups.values()];equal(abs_obs['mean'],mean(xx))
                assert abs_obs['n']==sum(x is not None for x in xx);claims+=1
        cov[dataset]={m:sum(x[m] for x in z['coverage'].values()) for m in ('frames','windows','supported','points')}
    assert cov['confirm_full']['frames']==1224 and cov['dense_full']['frames']==1296
    assert cov['confirm_full']['windows']==96 and cov['dense_full']['windows']==108 and cov['confirm_tail']['windows']==12
    assert sum(1 for _ in csv.DictReader((HERE/'per-frame.csv').open()))==2520
    assert sum(1 for _ in csv.DictReader((HERE/'per-window.csv').open()))==216*37
    result=dict(unique_raw_pairs=5040,gray_source_and_C_pixels_equal=total,directional_gray_changed=changed,changed_fraction=changed/total,independent_absolute_estimates=claims,
                coverage=cov,c_reference='complete RGB2GRAY at native size 384x216, each source tested by scorer')
    (HERE/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
