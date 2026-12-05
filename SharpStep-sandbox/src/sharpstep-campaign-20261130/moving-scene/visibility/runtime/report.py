from pathlib import Path
import csv
import json
import numpy as np


HERE = Path(__file__).resolve().parent
LIMIT_MS = 1000/30


def data(iteration,mode):
    with (HERE/f'{iteration}-{mode}.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==720
    return {(r['route'],int(r['start']),int(r['frame']),int(r['light'])):r for r in rows}


def db(rows,band,panel):
    sel = [r for r in rows if r.get(f'{band}_{panel}')]
    if not sel:
        return None
    e = sum(int(r[f'{band}_{panel}']) for r in sel)
    n = sum(int(r[f'{panel}_n']) for r in sel)
    return 10*np.log10(255**2*n/e)


def interval(v):
    x = np.asarray(v)
    w = np.random.default_rng(515257).multinomial(len(x),np.full(len(x),1/len(x)),12000)/len(x)
    return {'mean':float(x.mean()),'ci':np.quantile(w@x,[.025,.975]).tolist(),'routes':len(x)}


def summarize():
    expected = json.loads((HERE.parent/'results-holdout.json').read_text())['metrics']
    out = {}
    check = {}
    for it in (1,2):
        allrows = {m:data(it,m) for m in ('dis','farneback')}
        assert allrows['dis'].keys()==allrows['farneback'].keys()
        assert all(r['base_crc']==allrows['dis'][k]['base_crc'] for k,r in allrows['farneback'].items())
        runs = {}
        for light in (50,1000):
            keys = [k for k in allrows['dis'] if k[-1]==light]
            entry = {}
            methods = {}
            for m,table in allrows.items():
                rows = [table[k] for k in keys]
                t = np.array([float(r['final_ms']) for r in rows])
                b = np.array([float(r['base_ms']) for r in rows])
                use = np.array([int(r['age_frames']) if r['age_frames'] else -1 for r in rows])
                methods[m] = dict(frames=len(t),own_final_in_time=int((t<=LIMIT_MS).sum()),
                                  own_any_in_time=int((b<=LIMIT_MS).sum()),fallback_to_previous=int((use>0).sum()),
                                  missing=int((use<0).sum()),final_ms=np.percentile(t,[50,95,99]).tolist(),
                                  base_ms=np.percentile(b,[50,95,99]).tolist(),
                                  source_jitter_p95_ms=float(np.percentile([float(r['producer_jitter_ms']) for r in rows],95)))
            entry['methods'] = methods
            joint = [k for k in keys if all(allrows[m][k]['selected'] for m in allrows)]
            entry['joint_visible'] = len(joint)
            for band in ('final','used'):
                for panel in ('full','panel'):
                    diffs = []
                    for route in sorted({k[0] for k in keys}):
                        subset = [k for k in (keys if band=='final' else joint) if k[0]==route]
                        if subset:
                            pair = [db([allrows[m][k] for k in subset],band,panel) for m in ('dis','farneback')]
                            diffs.append(pair[1]-pair[0])
                    entry[band+'_'+panel+'_gain_db'] = interval(diffs)
            runs[str(light)] = entry
            gold = expected[str(light)]['moving']['gains']['farneback_vs_fast']
            check[str(light)] = max(abs(entry['final_'+key+'_gain_db']['mean']-gold[label]['mean']) for key,label in (('full','full'),('panel','moving_object')))
        out[str(it)] = runs
        if it==1:
            originals = allrows
        else:
            assert all(originals[m][k]['final_crc']==r['final_crc'] for m,tab in allrows.items() for k,r in tab.items())
    assert max(check.values())<.005,check
    (HERE/'results.json').write_text(json.dumps(dict(runs=out,repeated_full_images_equal=True,
        delta_db_abs_difference_from_offline=check,deadline_from='raw-ready',hosts=1,cores=list(range(24,30))),indent=1)+'\n')


if __name__=='__main__':
    summarize()
