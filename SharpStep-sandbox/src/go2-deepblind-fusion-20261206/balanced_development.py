"""Generate new, disjoint training and validation worlds with all three physical surfaces in both partitions."""
from collections import Counter
import os
from pathlib import Path
import sys
import traceback

import numpy as np

from study_data import HERE, write_rows
import acquisition as ac
import reversal
from confirmation_data import design, build
from data import read
from independent_checks import main as stream_checks
from next_cohort import labels
from next_validation_decision import archived_routes
from selection import digest
from terrain_surface import capture

ROOT=HERE/'balanced-development'
MASTER=1786206


def roster():
    ROOT.mkdir(exist_ok=True)
    spec,routes=design(ROOT,MASTER,18)
    families=sorted({r['family'] for r in routes})
    role={f:('validation' if i//3 in (2,5) else 'train') for i,f in enumerate(families)}
    docs=[dict(family=f,role=role[f],terrain=next(c['surface'] for c in spec if c['family']==f)) for f in families]
    subs=Counter((r['role'],r['terrain']) for r in docs)
    if set(subs.values())!={2,4} or len(subs)!=6:
        raise ValueError('Unbalanced terrain partitions')
    audit=[]
    for p in archived_routes():
        if p.parent==ROOT:
            continue
        old=read(p)
        for k in ('family','seed','scene'):
            if {r[k] for r in routes}&{r[k] for r in old}:
                raise ValueError(('Overlapping populations',k,p))
        audit.append(dict(roster=str(p),families=len({r['family'] for r in old}),sha256=digest(p)))
    # The next prospective roster may still be under construction. Check its reserved world seeds too.
    fourth=read(HERE/'round4/registration.json')['master']
    other=set(np.random.default_rng(fourth).choice(np.arange(710000000+fourth%1000000,710900000+fourth%1000000),24,replace=False))
    if {r['seed'] for r in routes}&other:
        raise ValueError('Overlapping preregistered fourth cohort')
    write_rows(ROOT/'prior-rosters.csv',audit)
    write_rows(ROOT/'roles.csv',docs)
    return spec,routes


def verify(spec,routes):
    wanted={r['clip_id']:r['surface'] for r in spec}
    from shutter_visibility import rows
    declared={r['family']:r['role'] for r in rows(ROOT/'roles.csv')}
    groups={(r['route'],r['frame']):r for r in rows(HERE/'groups'/(ROOT.name+'.csv'))}
    records=[]
    for r in routes:
        key=r['key']
        physics=Path(r['motion']).parent
        actual=read(physics/'metadata.json')['terrain_id']
        if actual!=wanted[key]:
            raise ValueError(('Wrong mechanical terrain',key,actual))
        records.append(dict(family=r['family'],route=key,role=declared[r['family']],terrain=actual,frames=150,
                            strong=sum(int(groups[key,str(j)]['strong']) for j in range(150)),
                            collider_sha256=digest(physics/'terrain-surface.npz')))
    write_rows(ROOT/'population.csv',records)


def main():
    if len(sys.argv)>1 and sys.argv[1]=='one':
        reversal.DEST=ROOT
        try:
            capture(sys.argv[2],Path(sys.argv[3]),reversal.continuous_capture)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    spec,routes=roster()
    if sys.argv[1]=='design':
        return
    ac.HERE=ROOT
    ac.__file__=str(Path(__file__).resolve())
    ac.lane((10,spec))
    build(ROOT,routes)
    labels(ROOT)
    stream_checks(ROOT.name)
    verify(spec,routes)


if __name__=='__main__':
    main()
