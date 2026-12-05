import csv,json
from collections import Counter
import numpy as np
from register import HERE,write
from streams import any_source,ride_info,attitude
from modules import geo

POLICIES=['raw','classic','neural','cascade']
def quant(v):return None if len(v)==0 else [float(q) for q in np.quantile(np.asarray(v,float),[0,.5,.95,1])]

def reference(z):
    if not z['raw']['ok']:return z['raw']['errors']['0.0']
    if z['src'] in ['calibration','holdout']:
        d,_,r,*_=ride_info(z['src']);t=d['left_t'][[z['ids'][0],z['ids'][-1]]]
        return float(np.rad2deg(geo.integral(d,*t,r['axes'][0]).magnitude()))
    m=any_source(z['src']);t=m['t'][[z['ids'][0],z['ids'][-1]]]
    q=attitude(m['st'],m['sw'],t);return float(np.rad2deg((q[0].inv()*q[1]).magnitude()))

def choose(z,p,limit):
    # Common deadline starts at the observed final refusal of raw, after having buffered the window.
    raw=z['raw'];extra=0.;who='raw'
    if raw['ok'] or p=='raw':return raw,extra,who
    a,b=z['non_neural'],z['neural']
    if p=='classic' or (p=='cascade' and a['result']['ok']):
        final=a['result'];extra=a['ms'];who='classic'
    elif p=='neural':
        final=b['result'];extra=b['ms'];who='neural'
    else:
        final=b['result'];extra=a['ms']+b['ms'];who='neural'
    if p=='cascade' and 'timing' in z:
        extra=z['timing']['extra_ms']
    return (final if extra<=limit else raw),extra,who

def resolve(q,true):
    if not q['ok']:return dict(good=False,worse=False,wrong=False,bad5=False)
    err=q['errors']['0.0'];wrong=true>=1 and err>=q['inverse']
    return dict(good=err<=2 and err<true and not wrong,worse=err>true,wrong=wrong,bad5=err>5)

def stage(stage):
    rows=[json.loads(p.read_text()) for p in sorted((HERE/'results'/stage).glob('*/*.json'))]
    group=lambda z:z['b'] if stage!='anymal' else z['src']
    groups=sorted(set(group(z) for z in rows))
    boot=np.random.default_rng(4129).integers(0,len(groups),(10000,len(groups)))
    for z in rows:
        z['true']=reference(z)
        path=HERE/'timing'/stage/z['src']/f"{z['b']}-{z['i']}.json"
        if path.exists():z['timing']=json.loads(path.read_text())
    failed=[z for z in rows if not z['raw']['ok']]
    if stage!='calibration':assert all('timing' in z for z in failed)
    outcomes={};bywin=[];gate={}
    for name,cap in [('full',np.inf),('33ms',100/3),('100ms',100),('500ms',500),('2000ms',2000)]:
        policies={};errors={}
        for p in POLICIES:
            sets=[choose(z,p,cap) for z in rows]
            ok=np.array([q['ok'] for q,_,_ in sets]);err=np.array([q['errors']['0.0'] for q,_,_ in sets])
            errors[p]=err
            added=[];tot=[];extra=[];all_labels=[]
            for z,(q,ms,who) in zip(rows,sets):
                res=resolve(q,z['true']);all_labels.append(res)
                if not z['raw']['ok']:
                    if q['ok']:added.append(res)
                    extra.append(ms)
                if p=='cascade' and 'timing' in z:tot.append(z['timing']['elapsed_ms'])
                else:tot.append(z['raw_ms']+ms)
                if name=='full':
                    bywin.append(dict(stage=stage,src=z['src'],block=z['b'],window=z['i'],j=z['j'],frames=len(z['ids']),
                          truth_deg=z['true'],raw_valid=z['raw']['ok'],policy=p,method=who,accepted=q['ok'],
                          error_deg=q['errors']['0.0'],wrong=res['wrong'],worse=res['worse'],bad5=res['bad5'],
                          useful=res['good'],decode_ms=z['decode_ms'],raw_ms=z['raw_ms'],extra_ms=ms,total_ms=tot[-1]))
            mean=np.mean([np.mean(err[[group(z)==g for z in rows]]) for g in groups])
            policies[p]=dict(n=len(rows),valid=int(ok.sum()),mean_error_equal_cluster=float(mean),median=float(np.median(err)),
                p95=float(np.quantile(err,.95)),added_accepted=len(added),added={k:sum(a[k] for a in added) for k in ['good','worse','wrong','bad5']},
                all={k:sum(a[k] for a in all_labels) for k in ['good','worse','wrong','bad5']},
                policy_extra_ms_on_raw_fail=quant(extra),post_window_total_wall_ms=quant(tot))
        for p in POLICIES:
            for base in ['raw','classic']:
                gains=errors[base]-errors[p]
                cl=np.array([np.mean(gains[[group(z)==g for z in rows]]) for g in groups])
                policies[p]['gain_vs_'+base]=dict(mean=float(np.mean(cl)),ci95=np.quantile(cl[boot].mean(axis=1),[.025,.975]).tolist(),
                                                   by_group=cl.tolist())
        outcomes[name]=policies
    comp={}
    for z in failed:
        a=z['non_neural']['result'];b=z['neural']['result']
        key=f"classic_{int(a['ok'])}_neural_{int(b['ok'])}"
        comp[key]=comp.get(key,0)+1
    rate=lambda predicate:[z for z in failed if predicate(z)]
    exclusive=rate(lambda z:not z['non_neural']['result']['ok'] and z['neural']['result']['ok'])
    pure=rate(lambda z:z['non_neural']['result']['ok'] and not z['neural']['result']['ok'])
    cases=[dict(id=[z['src'],z['b'],z['i']],truth=z['true'],error=z['neural']['result']['errors']['0.0'],
                **resolve(z['neural']['result'],z['true'])) for z in exclusive]
    cost=dict(decode_rectify_buffer_ms=quant([z['decode_ms'] for z in rows]),raw_ms=quant([z['raw_ms'] for z in rows]),
              classic_extra_ms=quant([z['non_neural']['ms'] for z in failed]),
              neural_extra_ms=quant([z['neural']['ms'] for z in failed]),
              cascade_real_extra_ms=quant([z['timing']['extra_ms'] for z in failed if 'timing' in z]))
    return dict(windows=len(rows),groups=groups,raw_failed=len(failed),
        neural_calls_after_classic=sum(not z['non_neural']['result']['ok'] for z in failed),
        exclusive_net=cases,exclusive_classic=len(pure),overlap=comp,
        failed_truth_deg=quant([z['true'] for z in failed]),outcomes=outcomes,cost=cost),bywin

def main():
    results={};rows=[]
    for s in ['calibration','holdout','anymal']:
        results[s],r=stage(s);rows.extend(r)
    with (HERE/'windows.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    write(HERE/'summary.json',results)
if __name__=='__main__':main()
