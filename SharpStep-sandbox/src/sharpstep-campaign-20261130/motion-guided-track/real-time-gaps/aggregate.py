"""Rebuild counts, losses and response-time curves from per-point coordinates."""
from collections import defaultdict
import csv
import numpy as np
from source import H,read,write
ARMS=('cv','phase','homography','gyro')
LIMIT=(1,2,5,10,100/3-10)
def get(ride):
    rows=read(ride+'-timing.json');agg=defaultdict(list)
    with np.load(H/(ride+'-points.npz')) as points:
        for w in rows:
            p=w['key'];ref=points[p+'_ref'];known=np.isfinite(ref).all(1);base=points[p+'_base_ok'];fail=~base;has=fail.any()
            row=[]
            base_result=None
            for arm in ARMS:
                xy=points[p+'_'+arm];valid=np.isfinite(xy).all(1)
                e=np.linalg.norm(xy-ref,axis=1);correct=valid&known&(e<=2)
                penalty=np.minimum(np.where(valid,e,4.),4.)
                if base_result is None:base_result=xy[base].copy()
                np.testing.assert_array_equal(base_result,xy[base])
                assert np.all(valid[base])
                t=w['time'][arm]
                arrived=np.where(base,t['first'],t['total'])
                values=dict(frames=1,points=len(known),ref=int(sum(known)),failed=int(sum(fail)),failed_frames=int(has),ref_failed=int(sum(known&fail)),
                   reported_failed=int(sum(valid&fail)),ref_returned=int(sum(valid&known&fail)),ref_correct_return=int(sum(correct&fail)),
                   reported_unverified=int(sum(valid&~known&fail)),ref_false_return=int(sum(valid&known&~correct&fail)),
                   ref_accurate=int(sum(correct)),ref_error_sum=float(penalty[known].sum()),
                   no_recovery_ref_accurate=int(sum(correct&base)),no_recovery_ref_rejected=int(sum(known&fail)))
                for dd in LIMIT:
                    tag=f'{dd:.3f}'
                    values['accurate_'+tag]=int(sum(correct&(arrived<=dd)))
                    values['saved_'+tag]=int(sum(correct&fail&(arrived<=dd)))
                    values['base_'+tag]=int(sum(correct&base&(arrived<=dd)))
                row.append((arm,t,values))
            typ='gap' if w['name'].startswith('gap') else 'regular'
            tag=w['name'].split('-')[0] if typ=='regular' else w['name']
            for kind in [typ,typ+'_'+tag]:
                agg[kind].append(row)
    out={}
    for kind,batch in agg.items():
        methods={}
        for j,arm in enumerate(ARMS):
            train=[v[j] for v in batch]
            vals={key:sum(v[key] for _,_,v in train) for key in train[0][2]}
            vals.update(ref_epe_4=vals['ref_error_sum']/vals['ref'] if vals['ref'] else None,
                coverage_pct=100*vals['ref']/vals['points'] if vals['points'] else None)
            for tick,cut in [('total_all',False),('total_fail',True),('cpu_fail',True),('first',False)]:
                x=[t['cpu' if tick.startswith('cpu') else ('total' if tick.startswith('total') else 'first')] for _,t,v in train if not cut or v['failed_frames']]
                vals[tick]=[float(a) for a in np.percentile(x,[50,95])] if x else None
            methods[arm]=vals
        out[kind]=methods
    return out
def main():
    phases={r:get(r) for r in ('calibration','holdout')}
    write('results.json',phases)
    with (H/'blocks.csv').open('w') as fp:
        keys=['frames','points','ref','failed','ref_failed','ref_correct_return','ref_false_return','reported_unverified','saved_10.000','ref_accurate','accurate_10.000','ref_epe_4']
        csvw=csv.writer(fp);csvw.writerow(['ride','subset','method']+keys)
        for r,conds in phases.items():
            for k,methods in conds.items():
                for a,v in methods.items():csvw.writerow([r,k,a]+[v[s] for s in keys])
    return phases
if __name__=='__main__':main()
