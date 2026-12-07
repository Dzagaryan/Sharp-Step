"""Measure whether updating solution coefficients changes the benefit of each direct robot input."""
from collections import defaultdict
import numpy as np

from choice_cohorts import mapping
from convergence_validation import PAIRS
from shutter_visibility import rows
from solution_calibration import RECIPES
from solution_calibration_study import ROOT
from study_data import HERE, ARMS, write_rows

SUBSPACE = HERE/'exposure-subspace'


def bootstrap(values, statistic):
    values=np.asarray(values,dtype=float)
    draws=np.random.default_rng(126206).integers(len(values),size=(20000,len(values)))
    estimate=statistic(values.mean(axis=0))
    limits=np.quantile(statistic(values[draws].mean(axis=1)),(.025,.975))
    return dict(estimate=estimate, low=limits[0], high=limits[1])


def shares():
    dest=SUBSPACE/'unused-share.csv'
    if dest.exists():
        return
    results=[]
    for path in sorted((SUBSPACE/'frames').glob('*/*.csv')):
        rec=rows(path)
        families=defaultdict(list)
        for r in rec:
            families[r['family']].append((float(r['unseen_before'])-float(r['unseen_after']),
                                         float(r['total_before'])-float(r['total_after'])))
        means=np.array([np.mean(families[f],axis=0) for f in sorted(families)])
        # A family with a negative change can make the ratio singular in a bootstrap draw.
        # Report contributions in original units where a percentage share has no stable denominator.
        if (means[:,1] <= 0).any():
            continue
        results.append(dict(model=path.parent.name,arm=path.stem,frames=len(rec),families=len(means),
                            **bootstrap(means,lambda x:100*x[...,0]/x[...,1])))
    if len(list((SUBSPACE/'frames').glob('*/*.csv')))==4 and results:
        write_rows(dest,results)


def interactions(mode):
    source=ROOT/'scores'/mode
    if not all((source/(arm+'.csv')).is_file() for arm in ARMS):
        return
    dest=ROOT/'input-interactions'/(mode+'.csv')
    if dest.exists():
        return
    metrics={}
    for arm in ARMS:
        rec=rows(source/(arm+'.csv'))
        for condition in ('native','off'):
            sample=[r for r in rec if r['condition']==condition]
            by=mapping(sample,'mse')
            if len(by)!=len(sample) or len(by)!=1155:
                raise ValueError('Duplicate or missing scored frames')
            metrics[arm,condition]=by
    ref=metrics['rgb','off']
    if any(v.keys()!=ref.keys() for v in metrics.values()):
        raise ValueError('Unpaired image comparison')
    families=sorted({key[0] for key in ref})
    result=[]
    for a,b in (*PAIRS,('path','path_sensors')):
        cells=[metrics[arm,condition] for condition in ('off','native') for arm in (a,b)]
        means=[[np.mean([col[k] for k in ref if k[0]==f]) for col in cells] for f in families]
        # Gains share a frame population. Each uses the identical solver state for its
        # own numerator and denominator; their signed difference is in percentage points.
        def change(x):
            return 100*(x[...,1]/x[...,0]-x[...,3]/x[...,2])
        result.append(dict(model=mode,base_arm=a,new_arm=b,frames=len(ref),families=len(families),
                           **bootstrap(means,change)))
    write_rows(dest,result)


def update():
    shares()
    for mode in RECIPES:
        interactions(mode)


if __name__=='__main__':
    update()
