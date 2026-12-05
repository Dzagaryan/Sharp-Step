from model import *
sys.path.insert(0,str(HERE.parent/'go2-motor-search'))
from aggregate import intervals
def analyze(split):
    ws=windows(split);clock=read(OUT/'replay'/split/'clock.json');rows={v['j']:v for v in clock};blocks=np.array([w['block'] for w in ws]);cf=read(OUT/'FROZEN.json');res={}
    assert len(rows)==len(ws)
    for h in (20,50):
        counts=[];e=[];radii=[];pooled=[];measured_times=[]
        for w in ws:
            j=w['j'];row=rows[j]
            with np.load(OUT/'replay'/split/f'{j}.npz') as raw,np.load((HERE if split=='val' else OUT)/'records'/split/f'{j}.npz') as obs:
                np.testing.assert_array_equal(raw['past_id'],obs['past_id'])
                ids=obs['ids'+str(h)];y=obs['obs'+str(h)];n=row['past_id_count']
                assert n==len(raw['past_id'])
                cs={k.split('_',1)[1]:err(raw[k][ids],y) for k in raw.files if k.startswith(str(h)+'_')}
                for k,v in cs.items():assert np.isfinite(v).all()
                counts.append([n,len(ids)])
                e.append({k:float(v.mean()) if len(v) else np.nan for k,v in cs.items()})
                radii.append({k:100.*float((v<=1).mean()) if len(v) else np.nan for k,v in cs.items()})
                pooled.append(cs)
                measured_times.append([row['sink_vs_nominal'],row['sink_after_publish']])
        counts=np.array(counts);e={k:np.array([a[k] for a in e]) for k in e[0]};rr={k:np.array([a[k] for a in radii]) for k in radii[0]};tim=np.array(measured_times)
        dt=np.array([(w['t'][3 if h==20 else 4]-w['clock'])*1000 for w in ws]);on=tim[:,0]<=dt
        m=intervals(e['ordinary']-e['motor'],blocks)
        res[h]=dict(n_windows=len(ws),n_with_labels=int(sum(counts[:,1]>0)),n_probes=int(counts[:,0].sum()),verified=int(counts[:,1].sum()),n_ontime=int(on.sum()),ontime_pct=float(100*on.mean()),n_ontime_actual_publish=int((tim[:,1]<=dt).sum()),first_second_ms=np.quantile(tim[:,0],[0,.5,.95,1]).tolist(),
            evaluation=cf['selection'][str(h)],absolute={k:intervals(v,blocks) for k,v in e.items()},improvement=m,within_1_percent={k:intervals(v,blocks) for k,v in rr.items()},all_diffs={k:intervals(v-e['motor'],blocks) for k,v in e.items() if k!='motor'},ontime_improvement=intervals((e['ordinary']-e['motor'])[on],blocks[on]),pooled_q50_q95={k:np.quantile(np.concatenate([v[k] for v in pooled]),[.5,.95]).tolist() for k in e})
    write(OUT/f'{split}-result.json',res)
    if split=='val':
        info=res[50];gate=min(info['improvement']['mean'],info['all_diffs']['simple']['mean'])>=.10 and info['ontime_pct']>=95
        write(OUT/'GATE.json',dict(passed=bool(gate),utc=time.strftime('%FT%TZ',time.gmtime()),improvement=info['improvement']['mean'],ontime_pct=info['ontime_pct'],reason='registered 0.10 px192 and at least 95% of all scheduled packets on time'))
    print({k:(v['improvement']['mean'],v['improvement']['ci95'],v['ontime_pct'],v['n_with_labels']) for k,v in res.items()})
if __name__=='__main__':analyze(sys.argv[1])
