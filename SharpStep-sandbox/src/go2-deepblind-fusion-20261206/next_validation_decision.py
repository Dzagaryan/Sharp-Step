"""Read the complete third validation matrix before preparing the next fresh independent route families."""
import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path
import numpy as np
from confirmation_data import design,build
from data import read
from independent_checks import main as stream_checks
from inverse_screen import NAMES3
from next_cohort import labels
from screen import SEEDS
from selection import digest
from study_data import HERE,PREVIOUS,ARMS,write_rows,save_json
import acquisition as ac
import reversal

ROOT=HERE/'round4'
FRESH=HERE/'prospective-4'
MASTER=1676206


def manifest(path):
    with path.open() as f:return list(csv.DictReader(f))


def archived_routes():
    prior=[p for p in sorted(HERE.glob('*/routes.json')) if p.parent!=FRESH]
    return [*prior,PREVIOUS/'routes.json',PREVIOUS/'reversal/routes.json',PREVIOUS.parent/'go2-deblur-multimodal-20261204/routes.json']


def register():
    file=ROOT/'registration.json'
    fixed={str(p.relative_to(HERE)):digest(p) for p in (ROOT/'decision-protocol.txt',HERE/'next_validation_decision.py',HERE/'groups/thresholds.json')}
    if file.exists():
        if read(file)['files']!=fixed:raise ValueError('Fourth-cohort rule changed')
        return
    old=archived_routes()
    worlds=set(np.random.default_rng(MASTER).choice(np.arange(710000000+MASTER%1000000,710900000+MASTER%1000000),24,replace=False))
    for p in old:
        r=read(p)
        if worlds&{x['seed'] for x in r} or {x+1000000 for x in worlds}&{x['scene'] for x in r}:raise ValueError(('Random cohort collision',p))
    save_json(file,dict(master=MASTER,files=fixed,prior_route_lists={str(p):digest(p) for p in old}))


def frame_mse(path,arm,ref):
    scores={}
    for r in manifest(path):
        if r.get('arm',arm)!=arm or r.get('condition','native')!='native':continue
        k=(r['family'],r['route'],r['frame'])
        if k in scores:return None
        scores[k]=float(r['mse'])
    if scores.keys()!=ref:return None
    families=sorted({k[0] for k in ref})
    return float(np.mean([np.mean([scores[k] for k in ref if k[0]==f]) for f in families]))


def pictures(ref):
    sources={}
    def add(name,path):
        if path.is_file() and path not in sources:sources[path]=name
    for r in manifest(HERE/'all-runs.csv'):
        if r['arm']=='rgb' and r['seed'] in (str(SEEDS[0]),'126206','642501'):
            add(r['model'],HERE/r['validation_frames'])
    for p in (HERE/'round3/validation').glob(f'*-rgb-{SEEDS[0]}.csv'):add(p.stem,p)
    for arch in NAMES3:
        p=HERE/'round3/fits'/f'{arch}-rgb-{SEEDS[0]}'/'validation.csv'
        add(arch,p)
    valid=[];skipped=[]
    for p,name in sorted(sources.items()):
        try:score=frame_mse(p,'rgb',ref)
        except (KeyError,ValueError):score=None
        if score is None:
            skipped.append(dict(model=name,path=str(p.relative_to(HERE)),reason='different schema or frame roster'));continue
        valid.append(dict(model=name,mse=score,path=str(p.relative_to(HERE)),sha256=digest(p)))
    return sorted(valid,key=lambda r:(r['mse'],r['path'])),skipped


def decision():
    if (ROOT/'search-decision.json').is_file():return True
    paths={(a,t):HERE/'round3/fits'/f'{a}-{t}-{SEEDS[0]}' for a in NAMES3 for t in ARMS}
    if not all((p/'done.json').is_file() for p in paths.values()):return False
    ref={(r['family'],r['route'],r['frame']) for r in manifest(HERE/'sharp-hypotheses/cache/historical/frames.csv')}
    if len(ref)!=87 or len(paths)!=100:raise ValueError('Unexpected validation scope')
    rgb,skipped=pictures(ref);best=rgb[0]
    write_rows(ROOT/'rgb-candidates.csv',rgb)
    if skipped:write_rows(ROOT/'excluded-incomparable-rows.csv',skipped)
    records=[];hashes={}
    def gain(x,y):return 100*(1-y/x)
    steps=('trajectory','direct_command','raw_sensors')
    for arch in NAMES3:
        values={}
        for arm in ARMS:
            dest=paths[arch,arm];vfile=dest/'validation.csv'
            m=frame_mse(vfile,arm,ref)
            if m is None:raise ValueError(('Incomplete validation arm',arch,arm))
            np.testing.assert_allclose(m,read(dest/'done.json')['best'],rtol=0,atol=2.e-5)
            values[arm]=m;hashes[str(vfile.relative_to(HERE))]=digest(vfile)
        total=gain(best['mse'],values['full'])
        added=(gain(values['rgb'],values['path']),gain(values['path'],values['path_commands']),gain(values['path_commands'],values['full']))
        records.append(dict(arch=arch,**values,vs_best_rgb=total,vs_own_rgb=gain(values['rgb'],values['full']),
                            **dict(zip(steps,added)),commands_over_raw=gain(values['path_sensors'],values['full']),
                            smallest_step=steps[int(np.argmin(added))],all_targets=total>=30 and min(added)>=10))
    write_rows(ROOT/'third-series-validation.csv',records)
    successful=[r['arch'] for r in records if r['all_targets']]
    save_json(ROOT/'search-decision.json',dict(rgb_baseline=best,validation_frames=87,architectures=20,completed_arms=100,
              strong_candidates=successful,next_action='confirm qualifying validation candidate' if successful else 'diagnose bottlenecks and train 10 new literature methods plus 10 new original methods',
              smallest_step_counts={s:sum(r['smallest_step']==s for r in records) for s in steps},sources=hashes))
    return True


def capture():
    if (FRESH/'cohort-check.json').is_file():return
    FRESH.mkdir(exist_ok=True)
    spec,routes=design(FRESH,MASTER,24)
    checks=[]
    for p in archived_routes():
        other=read(p)
        for k in ('family','seed','scene'):
            if {r[k] for r in routes}&{r[k] for r in other}:raise ValueError(('Overlapping routes',p,k))
        checks.append(dict(prior=str(p),prior_routes=len(other),manifest_sha256=digest(p),overlapping_families=0,overlapping_seeds=0,overlapping_scenes=0))
    write_rows(ROOT/'fresh-route-audit.csv',checks)
    ac.HERE=FRESH;ac.__file__=str(Path(__file__).resolve())
    ac.lane((9,spec));build(FRESH,routes);labels(FRESH);stream_checks(FRESH.name)


def queue():
    register()
    while not decision():time.sleep(30)
    capture()


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='one':
        reversal.DEST=FRESH
        try:reversal.continuous_capture(sys.argv[2],Path(sys.argv[3]))
        except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('queue','check'));args=parser.parse_args()
    if args.action=='queue':queue()
    else:
        register();print('Validation complete:',decision())
