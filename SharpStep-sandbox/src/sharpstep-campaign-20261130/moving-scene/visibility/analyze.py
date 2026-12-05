from pathlib import Path
import json
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
REGIONS = ('full','moving_object','background','newly_visible')


def inputs(stage):
    start_id = 1 if stage=='dev' else 16
    data = []
    for i in range(start_id,start_id+15):
        group = []
        for start in (38,98):
            p = HERE/'scores'/stage/f'{i:04}'/f'{start}.json'
            while not p.is_file():
                time.sleep(2)
            v = json.loads(p.read_text())
            assert v['route']==f'{i:04}' and v['start']==start
            if stage=='dev':
                original = json.loads((HERE.parent/'scores'/f'{i:04}'/f'{start}.json').read_text())
                for scenario in ('0','1'):
                    for l in ('50','200','1000'):
                        assert v['results'][scenario][l]['fast']['regions']==original['results'][scenario]['methods'][l]['mosaic']['regions']
            group.append(v['results'])
        data.append(group)
    return data


def aggregate(data,scenario,l):
    arms = data[0][0][scenario][l]
    by_arm = {}
    for arm in arms:
        by_region = {}
        for region in REGIONS:
            vals = []
            for group in data:
                sums = np.sum([w[scenario][l][arm]['regions'][region] for w in group],0)
                vals.append(float(10*np.log10(255**2*sums[1]/sums[0])) if sums[1] else np.nan)
            by_region[region] = np.asarray(vals)
        for metric in ('epe','ret'):
            vals = []
            for group in data:
                tr = [w[scenario][l][arm]['track'] for w in group]
                n = sum(q['visible_all'] for q in tr)
                vals.append(sum(q[metric]*q['visible_all'] for q in tr if q['visible_all'])/n if n else np.nan)
            by_region[metric] = np.array(vals)
        if 'flow_error' in arms[arm]:
            for region in ('full','moving_object','background'):
                sums = np.array([np.sum([w[scenario][l][arm]['flow_error'][region] for w in group],axis=0) for group in data])
                by_region['flow_'+region] = sums[:,0]/sums[:,1]
            by_region['processing_ms'] = np.array([np.mean([w[scenario][l][arm]['processing_ms'] for w in group]) for group in data])
        by_arm[arm] = by_region
    return by_arm


def select():
    data = inputs('dev')
    def winner(light,region,options):
        vals = aggregate(data,'1',light)
        eligible = [arm for arm in options if np.nanmean(vals[arm]['full']-vals['fast']['full']) >= -.05]
        return max(eligible,key=lambda a:np.nanmean(vals[a][region]))
    flow = winner('1000','moving_object',['fast','medium','fine','farneback'])
    gate = winner('50','newly_visible',['fast']+[f'fast/spatial/{x}' for x in (.5,1.,2.)])
    out = dict(flow=flow,gate=gate,routes=list(range(1,16)),windows=30)
    (HERE/'selection.json').write_text(json.dumps(out,indent=1)+'\n')


def stat(v):
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0)
    w = np.random.default_rng(74631).multinomial(len(v),np.full(len(v),1/len(v)),10000)/len(v)
    return dict(mean=float(v.mean()),ci=np.quantile(w @ v,[.025,.975]).tolist(),n=len(v))


def report(stage):
    data = inputs(stage)
    selected = json.loads((HERE/'selection.json').read_text())
    output = {}
    for l in ('50','200','1000'):
        section = {}
        for scenario,label in (('0','fixed'),('1','moving')):
            vals = aggregate(data,scenario,l)
            comparisons = {}
            for arm,x in vals.items():
                for baseline in ('fast','base','burst_rgb','spatial'):
                    if arm == baseline:
                        continue
                    d = {}
                    for k,v in x.items():
                        if k not in vals[baseline]:
                            continue
                        delta = v-vals[baseline][k]
                        d[k] = stat(-delta if k.startswith('flow_') or k=='epe' else delta)
                    comparisons[arm+'_vs_'+baseline] = d
            section[label] = dict(methods={a:{k:stat(v) for k,v in m.items()} for a,m in vals.items()},
                                  gains=comparisons)
        output[l] = section
    (HERE/f'results-{stage}.json').write_text(json.dumps(dict(stage=stage,routes=len(data),windows=sum(map(len,data)),selected=selected,metrics=output),indent=1,allow_nan=False)+'\n')


if __name__ == '__main__':
    if sys.argv[1] == 'dev':
        select()
    report(sys.argv[1])
