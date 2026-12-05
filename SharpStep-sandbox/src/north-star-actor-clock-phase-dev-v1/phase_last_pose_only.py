import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'north-star-actor-time-marker-native-dev-v1'
def read(p):return json.loads(p.read_text())
def quant(a):
    q=float(np.quantile(a,.95,method='higher'))
    return q if np.isfinite(q) else None
def collect(p):
    frames,acts=(read(p/'events.json')[k] for k in ('frames','acts'))
    with np.load(p/'wall-clock.npz') as z:t=z['time_s'];h=z['host_s']
    centers=np.array([r['center_s'] for r in frames])
    sublast=(11.5/24)*.008
    ct=np.ceil((centers+sublast)*200-1e-9)/200
    np.testing.assert_allclose(ct,[r['closed_native_s'] for r in frames],rtol=0,atol=1e-8)
    ready=np.array([r['ready_host'] for r in frames])
    poll=np.array([r['poll_host'] for r in acts]);applied=np.array([r['applied_host'] for r in acts])
    actual={a['selected']:i for i,a in enumerate(acts) if a['selected'] is not None}
    return centers,t,h,ready,ct,poll,applied,actual
def replay(data,delta=0.,variant='tick'):
    centers,t,h,ready,ct,poll,actor,actual=data
    new=centers+delta;c_host=np.interp(new,t,h)
    if variant=='continuous':done=ready+c_host-np.interp(centers,t,h)
    elif variant=='instant':done=np.interp(new+(11.5/24)*.008,t,h)
    else:
        nct=np.ceil((new+(11.5/24)*.008)*200-1e-9)/200
        done=ready+(np.interp(nct,t,h)-np.interp(ct,t,h))
    # Publications are consumed in order and only the latest since the prior actor poll gets copied.
    tick=np.searchsorted(poll,np.maximum.accumulate(done),side='left')
    used={int(k):i for i,k in enumerate(tick) if k<len(actor)}
    estimated={f:k for k,f in used.items()}
    ages=[(actor[estimated[i]]-c_host[i])*1000 if i in estimated else np.inf for i in range(60)]
    actualage=[(actor[actual[i]]-c_host[i])*1000 if i in actual else np.inf for i in range(60)]
    hits=sum(estimated.get(i)==actual.get(i) for i in range(60))
    return ages,actualage,int(hits)
def main():
    cases={p.name:collect(p) for p in sorted((SOURCE/'cases').iterdir()) if (p/'finished.txt').exists()}
    assert len(cases)==8
    scan={}
    for method in ['tick','continuous','instant']:
        scan[method]=[]
        for d in np.arange(-9.75,10.01,.25):
            by={'hold':[],'linear':[]};truth={'hold':[],'linear':[]};matched=0;per={}
            for name,z in cases.items():
                a,a0,n=replay(z,d/1000,method);mode=name.rsplit('-',1)[1]
                by[mode].extend(a);truth[mode].extend(a0);matched+=n;per[name]=quant(a)
            scan[method].append(dict(phase_ms=d,p95={k:quant(v) for k,v in by.items()},eligible={k:int(np.isfinite(v).sum()) for k,v in by.items()},case_p95=per,zero_actual={k:quant(v) for k,v in truth.items()} if d==0 else None,zero_matched=matched if d==0 else None))
    primary=scan['tick'];base=next(r for r in primary if r['phase_ms']==0)
    assert base['zero_matched']/480>=.99,base
    rank=lambda v:(max(v['p95'][k] or np.inf for k in by),sum(v['p95'][k] or np.inf for k in by),abs(v['phase_ms']),v['phase_ms'])
    best={m:min(c,key=rank) for m,c in scan.items()}
    q=best['tick'];gain={k:base['p95'][k]-q['p95'][k] for k in by};pass_gate=min(gain.values())>=0 and (max(q['p95'].values())<=1000/30<max(base['p95'].values()) or min(gain.values())>=2)
    (HERE/'phase-fit.json').write_text(json.dumps(dict(base=base,selected=q,minimum_by_method=best,gain_ms=gain,pass_gate=bool(pass_gate),scans=scan),indent=1,allow_nan=False)+'\n')
    print(dict(base=base['p95'],truth=base['zero_actual'],matched=base['zero_matched'],best=q['phase_ms'],p95=q['p95'],gains=gain,gate=pass_gate,ideal=best['instant']['p95'],alternate=best['continuous']['p95']))
if __name__=='__main__':main()
