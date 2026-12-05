from pathlib import Path
import json
import time

import numpy as np


HERE = Path(__file__).resolve().parent
REGIONS = ('full', 'moving_object', 'background', 'newly_visible')
PAIRS = (('scene','rigid'), ('rigid','gyro'), ('scene','gyro'), ('gyro','dis'),
         ('gyro','base'), ('scene','base'))


def aggregates():
    records = []
    for i in range(1,16):
        route = f'{i:04}'
        starts = json.loads((HERE.parents[1]/'cfa-independent/images'/route/'complete.json').read_text())['windows']
        group = []
        for start in starts:
            paths = [root/'scores'/route/f'{start}.json' for root in (HERE, HERE.parent)]
            while any(not p.is_file() for p in paths):
                time.sleep(2)
            models, originals = [json.loads(p.read_text()) for p in paths]
            assert models['route'] == originals['route'] == route
            assert models['start'] == originals['start'] == start
            group.append((models['results'], originals['results']))
        records.append(group)
    return records


def errors(group, scenario, light, arm, region):
    if arm in ('base','gyro'):
        alias = 'mosaic' if arm == 'gyro' else 'base'
        return np.sum([y[scenario]['methods'][light][alias]['regions'][region] for _,y in group], axis=0)
    return np.sum([x[scenario][light][arm][region] for x,_ in group], axis=0)


def stat(d):
    d = np.asarray(d)
    d = d[np.isfinite(d)]
    if not len(d):
        return dict(n=0)
    draws = np.random.default_rng(8826).multinomial(len(d), [1/len(d)]*len(d), 12000)/len(d)
    return dict(mean=float(d.mean()), ci=np.quantile(draws @ d, [.025,.975]).tolist(),
                n=len(d), positive=int((d > 0).sum()))


def main():
    records = aggregates()
    out = {}
    for light in ('50','200','1000'):
        section = {}
        values = {}
        for scenario,label in (('0','fixed'),('1','moving')):
            levels = {}
            for arm in ('base','dis','gyro','rigid','scene'):
                by_region = {}
                for region in REGIONS:
                    nums = np.array([errors(group,scenario,light,arm,region) for group in records])
                    with np.errstate(divide='ignore',invalid='ignore'):
                        v = 10*np.log10(255**2*nums[:,1]/nums[:,0])
                    values[label,arm,region] = v
                    by_region[region] = dict(route_psnr=stat(v), sites=int(nums[:,2].sum()))
                levels[arm] = by_region
            effects = {a+'_vs_'+b: {r:stat(values[label,a,r]-values[label,b,r]) for r in REGIONS} for a,b in PAIRS}
            section[label] = dict(levels=levels, gains=effects)
        section['interactions'] = {a+'_vs_'+b: {r:stat((values['moving',a,r]-values['moving',b,r])-
            (values['fixed',a,r]-values['fixed',b,r])) for r in REGIONS} for a,b in PAIRS}
        out[light] = section
    (HERE/'results.json').write_text(json.dumps(dict(routes=len(records),windows=sum(map(len,records)),
        metrics=out),indent=1,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
