import csv
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def stage(ids):
    records=[];audit=0;path_count=None;counts={}
    for i in ids:
        items=read(H/'out'/(i+'.json'));bnum=i.split('-')[-1]
        with np.load(H/'out'/(i+'-points.npz')) as z:
            pp=z['paths'];path_count=len(pp)
            for rr in items:
                key=f"b{bnum}-s{rr['st']}";ref=z[key+'_ref'];known=np.isfinite(ref).all(1);xy=z[key+'_xy']
                for m,v in rr['methods'].items():
                    ix=np.where(np.all(pp==v['path'],axis=1))[0][0]
                    observed=xy[ix];d=np.linalg.norm(observed-ref,axis=1)
                    assert np.isfinite(observed).all(1).sum()==v['delivered']
                    if np.any(known):
                        score=np.minimum(np.nan_to_num(d,nan=4.),4.)[known].mean();np.testing.assert_allclose(score,v['loss'],atol=4e-7)
                        assert int(sum(d[known]<=2))==v['right']
                        assert v['loss']>=rr['methods']['endpoint_oracle']['loss']-1e-7
                        audit+=1
        for rec in items:records.append((i,rec))
    counts={'windows':len(records),'active':sum(r['eligible'] for _,r in records),'queries':sum(r['n'] for _,r in records),
            'refs':sum(r['references'] for _,r in records),'no_references':sum(r['references']==0 for _,r in records)}
    avail=[(i,r) for i,r in records if r['eligible'] and r['references']];means={}
    for a in avail[0][1]['methods']:
        byblock={}
        for n in ids:
            rr=[r for i,r in avail if i==n];ref=sum(r['references'] for r in rr)
            if not ref:continue
            byblock[n]=[sum(r['methods'][a]['loss']*r['references'] for r in rr)/ref,sum(r['methods'][a]['right'] for r in rr)/ref,
                   sum(r['methods'][a]['delivered'] for r in rr)/sum(r['n'] for r in rr)]
        total=sum(r['references'] for i,r in avail)
        means[a]=dict(block=np.mean(list(byblock.values()),axis=0).tolist(),by_block=byblock,
               micro_epe=sum(r['methods'][a]['loss']*r['references'] for i,r in avail)/total,
               micro_right=sum(r['methods'][a]['right'] for i,r in avail),micro_ref=total)
    return dict(arm=means,counts=counts,verified=audit,feasible_paths=path_count)
def main():
    o={}
    for name,ids in [('development',['calibration-'+str(x) for x in range(4)]),('short',['calibration-4','calibration-5']),('long',['holdout-'+str(x) for x in range(6)])]:o[name]=stage(ids)
    (H/'results.json').write_text(json.dumps(o,indent=1)+'\n')
    with (H/'blocks.csv').open('w') as fp:
        c=csv.writer(fp);c.writerow(['group','block','mode','capped_epe480','retention','delivered_in_verified_windows'])
        for n,r in o.items():
            for a,v in r['arm'].items():
                for b,m in v['by_block'].items():c.writerow([n,b,a,*m])
if __name__=='__main__':main()
