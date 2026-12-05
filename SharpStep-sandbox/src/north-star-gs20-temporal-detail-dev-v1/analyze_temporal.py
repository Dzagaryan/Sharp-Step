from pathlib import Path
import argparse,csv,json
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'north-star-original-gs20-restorers-v1'))
from analyze import per_state,clipcontrast,estimate,strata
M=['raw','Fast0','FastG','FastS','RGB3','NetS','GS8','TemporalR','TemporalS','TemporalC']
CONTROLS=[k for k in M if k!='TemporalC']
def read(p):return json.loads(p.read_text())
def run(root):
    cases={p.stem:read(p) for p in sorted((root/'scores').glob('*.json'))}
    assert set(cases)=={str(i) for i in range(41,51)}
    result={};ds=[]
    for g in ('all','high','low'):
        branches={k:per_state(z,g,M) for k,z in cases.items()}
        cov={k:sum(v['coverage'][k] for v in branches.values()) for k in ('windows','supported','points','frames')}
        cov['states']=sum(v['coverage']['supported']>0 for v in branches.values())
        a={m:{q:estimate([v['absolute'][m][q] for v in branches.values()]) for q in ('epe','retention','full','crop')} for m in M}
        rank=lambda m:(a[m]['epe']['mean'],-a[m]['retention']['mean'],-a[m]['full']['mean'],-a[m]['crop']['mean'],m)
        winner=min(CONTROLS,key=rank);gs20=min((m for m in CONTROLS if m!='GS8'),key=rank)
        eff={}
        for m in ('TemporalC','TemporalS','TemporalR','GS8'):
            for b in M:
                if b==m:continue
                vals={k:clipcontrast(z,branches[k],g,m,b) for k,z in cases.items()}
                eff[m+' vs '+b]={q:estimate([v[q] for v in vals.values()]) for q in ('epe','retention','full','crop')}
        gate=eff['TemporalC vs '+winner]
        gate_ok=gate['epe']['mean']>=(.020 if g=='high' else 0) and gate['retention']['mean']>=-.03 and min(gate['full']['mean'],gate['crop']['mean'])>=-.10
        use={}
        for method in ('TemporalR','TemporalS','TemporalC'):
            use[method]={q:estimate([float(np.mean([z['use'][method][i][q] for i in ids])) for z in cases.values() if (ids:=strata(z,g)[1])]) for q in ('allowed','changed','positive_weight')}
        result[g]=dict(coverage=cov,best=winner,best_GS20=gs20,absolute=a,matched=eff,gate=gate_ok,by_state=branches,use=use)
    payload=dict(tested_validation=10,registered_threshold=1.9910740651307515,groups=result,advance_to_test=bool(result['high']['gate'] and result['all']['gate']))
    (root/'results.json').write_text(json.dumps(payload,indent=1,allow_nan=False)+'\n')
    timing={m:[] for m in ('TemporalR','TemporalS','TemporalC')}
    for k in cases:
        v=read(root/'timing'/(k+'.json'))
        for m,x in timing.items():x.extend(v[m])
    (root/'times.json').write_text(json.dumps({k:{'n':len(v),'median_ms':float(np.quantile(v,.5,method='inverted_cdf')),'p95_ms':float(np.quantile(v,.95,method='inverted_cdf')),'maximum':max(v)} for k,v in timing.items()},indent=1)+'\n')
    with (root/'per-window.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['clip','first','high','range_px192','eligible','method','epe','retention'])
        for k,z in cases.items():
            for item in z['windows']:
                for m,v in item['scores'].items():w.writerow([k,item['first'],item['high'],item['ray'],item['support'],m,v['epe'],v['retention']])
    with (root/'per-frame.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['clip','frame','arm','sha','full_db_finite','crop8_db_finite'])
        for k,z in cases.items():
            for m,frames in z['photos'].items():
                for i,v in enumerate(frames):w.writerow([k,i,m,v['sha'],v['full'],v['crop']])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE);run(p.parse_args().root)
