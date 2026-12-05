from route import *
sys.path.insert(0,str(HERE.parent/'go2-motor-search'))
from aggregate import intervals
def run(split):
    ws=windows(split);d,_=source_data();change=d['ct'][1:][np.any(np.diff(d['cmd'],axis=0)!=0,axis=1)];clk=read(ROUTE/'replay'/split/'clock.json');rows={v['j']:v for v in clk}
    b=np.array([w['block'] for w in ws]);assert len(rows)==len(b)
    scores={};active_total=0;worst=0;nom=np.array([rows[w['j']]['sink_vs_nominal'] for w in ws]);actual=np.array([rows[w['j']]['sink_after_publish'] for w in ws])
    for h in (20,50):
        diff=[];cnt=[];ab=[];win=[]
        for w in ws:
            j=w['j'];cut=w['clock']-.0025;act=(cut-change[np.searchsorted(change,cut,'right')-1])<=.020
            with np.load(ROUTE/'replay'/split/f'{j}.npz') as raw,np.load(OUT/'replay'/split/f'{j}.npz') as old,np.load((OUT if split=='test' else HERE)/'records'/split/f'{j}.npz') as gold:
                assert bool(raw['route_active'])==act;np.testing.assert_array_equal(raw['past_id'],gold['past_id'])
                rr=raw[f'{h}_routed'];orig=old[f"{h}_{'motor' if act else 'ordinary'}"];np.testing.assert_array_equal(rr,orig)
                y=gold['obs'+str(h)];ii=gold['ids'+str(h)];cnt.append(len(ii))
                if h==50:active_total+=act
                a=err(raw[f'{h}_ordinary'][ii],y);c=err(rr[ii],y)
                ab.append([a.mean(),c.mean()] if len(ii) else [np.nan,np.nan]);win.append([100*(a<=1).mean(),100*(c<=1).mean()] if len(ii) else [np.nan,np.nan])
        ab=np.array(ab);cap=np.array([(w['t'][3 if h==20 else 4]-w['clock'])*1000 for w in ws]);win=np.array(win)
        scores[h]=dict(ordinary=float(np.nanmean(ab[:,0])),routed=float(np.nanmean(ab[:,1])),improvement=intervals(ab[:,0]-ab[:,1],b),percentage_within_1=np.nanmean(win,0).tolist(),n_ontime=int((nom<=cap).sum()),n_after_publish_ontime=int((actual<=cap).sum()),n=len(ws),verified=int(sum(cnt)),with_reference=int(np.sum(np.array(cnt)>0)))
    timing=dict(p50_p95_max_nominal=np.quantile(nom,[.5,.95,1]).tolist(),p50_p95_max_from_publish=np.quantile(actual,[.5,.95,1]).tolist())
    write(ROUTE/f'{split}-result.json',dict(scores=scores,timing=timing,routed_motor_slots=int(active_total),all_computed_versus_reference_outputs='byte-identical'))
    if split=='val':write(ROUTE/'GATE.json',dict(passed=scores[50]['improvement']['mean']>=.1 and scores[50]['n_ontime']>=.95*len(ws),delta=scores[50]['improvement']['mean'],ontime=scores[50]['n_ontime'],n=len(ws)))
if __name__=='__main__':run(sys.argv[1])
