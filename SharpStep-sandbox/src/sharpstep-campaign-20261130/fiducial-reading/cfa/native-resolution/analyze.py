"""Recompute signed effects on small plates with their actual population and route denominator."""
from pathlib import Path
import numpy as np,json,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from paths import read,write
from metrics import evaluate,ratios

def terms(events,gt,in_time):
    preds=[e['outputs'] if e['timely'] or not in_time else [] for e in events]
    total,_,outs=evaluate(gt,preds);eligible=set();good=set();errors=[];smallrows=[]
    for o,labels,reads in zip(outs,gt,preds):
        use=[];n=0
        for tag in labels:
            if not tag['eligible'] or tag['side_px']>=35:continue
            n+=1;eligible.add(tag['id'])
            if tag['id'] not in o['correct']:continue
            q=np.array(next(p['corners'] for p in reads if p['id']==tag['id']))
            err=float(np.linalg.norm(q-tag['corner'],axis=1).mean());errors.append(err)
            if err<=2:good.add(tag['id']);use.append(tag['id'])
        smallrows.append([n,use])
    return dict(total=total.tolist(),observed=outs,small=smallrows,eligible_ever=sorted(eligible),small_ever=sorted(good),
               small_errors=errors)
def aggregate(rows,phase):
    out={}
    for light in sorted({r['light'] for r in rows}):
        tab={};eligible={}
        for m in sorted({r['mode'] for r in rows if r['light']==light}):
            rr=[r for r in rows if r['light']==light and r['mode']==m]; arms={};events=[];costs=[];ledger=[];rns=0
            grand=0
            for r in rr:
                gt=read(HERE.parent/'captures'/phase/r['clip']/'truth.json');events.extend(r['events'])
                slot=r['events'][0]
                for e,g in zip(r['events'],gt):
                    costs.append(e['raw_bytes'])
                    if e['tiles']:rns+=sum((a[2]-a[0])*(a[3]-a[1]) for a in e['tiles'])
                    else:rns+=384*216
                    grand+=1
                    for i in e['ack']['ids']:
                        hit=next((x for x in g if x['id']==i and not x['absent']),None)
                        det=next(x for x in e['outputs'] if x['id']==i)
                        correct=hit is not None and np.linalg.norm(np.mean(det['corners'],0)-np.mean(hit['corner'],0))<=max(4.,.25*hit['side_px'])
                        small=bool(correct and hit['eligible'] and hit['side_px']<35 and np.linalg.norm(np.array(det['corners'])-hit['corner'],axis=1).mean()<=2.)
                        ledger.append([r['clip'],i,bool(e['timely']),bool(correct),small])
                for name,live in [('all',False),('live',True)]:
                    a=terms(r['events'],gt,live);arms.setdefault(name,{})[r['clip']]=a
            rt={}
            for name,groups in arms.items():
                total=np.sum([g['total'] for g in groups.values()],axis=0)
                units={k:[sum(p[0] for p in g['small']),sum(len(p[1]) for p in g['small'])] for k,g in groups.items()}
                den,num=np.sum(list(units.values()),axis=0)
                hits=[(k,i) for k,g in groups.items() for i in g['small_ever']]
                all_err=[e for g in groups.values() for e in g['small_errors']]
                rt[name]=dict(small_count=[int(num),int(den)],small_rate=num/den,small_world_mean=float(np.mean([b/a for a,b in units.values() if a])),
                              small_ever=hits,small_error=float(np.mean(all_err)) if all_err else None,small_worlds=units,all_counts=total.tolist(),overall=ratios(total))
            def pct(v):return np.quantile(v,[.5,.95,.99]).tolist()
            rt['host']=dict(frames=len(events),applied_in_time=sum(e['timely'] for e in events),
                raw_to_commit_ms=pct([(e['ack']['committed_ns']-e['arrival'])/1e6 for e in events]),
                scheduled_to_commit_ms=pct([(e['ack']['committed_ns']-e['scheduled'])/1e6 for e in events]),
                raw_to_input_ms=pct([(e['prepared']-e['arrival'])/1e6 for e in events]),
                decoder_ms=pct([(e['detected']-e['prepared'])/1e6 for e in events]),
                bytes=int(np.mean(costs)),report_bytes=sum(e['report_bytes'] for e in events), mean_detector_area_fraction=rns/(grand*384*216),
                additions=len(ledger),small_timely=sum(t and sm for _,i,t,c,sm in ledger),false_added=sum(not c for _,i,t,c,sm in ledger),ledger=ledger)
            tab[m]=rt
        def rank(m):
            s=tab[m];return s['live']['small_rate'],s['live']['overall']['useful'],-s['host']['raw_to_commit_ms'][1]
        if 'ordinary' not in tab:
            ordinary='ordinary-1.5-9'
            candidates=[m for m in tab if m.startswith('ordinary-') and m!=ordinary]
            unconstrained=max(candidates,key=rank)
            feasible=[m for m in candidates if tab[m]['host']['applied_in_time']>=.95*tab[m]['host']['frames'] and tab[m]['host']['false_added']<=tab[ordinary]['host']['false_added']]
            hi=max(feasible,key=rank) if feasible else unconstrained
            a,b=tab[hi],tab[ordinary]
            delta=a['live']['small_rate']-b['live']['small_rate']
            new=set(map(tuple,a['live']['small_ever']))-set(map(tuple,b['live']['small_ever']))
            applies=(delta>=(.05 if light==50 else .10) and len(new)>=(2 if light==50 else 3) and a['host']['false_added']<=b['host']['false_added'] and a['host']['applied_in_time']>=.95*a['host']['frames'])
            out[light]=dict(best_ordinary=hi,feasible=feasible,unrestricted_best=unconstrained,difference=delta,new_small=sorted(new),eligible_for_new_worlds=bool(applies),methods=tab)
            continue
        hi=max([m for m in tab if m.startswith('high')],key=rank)
        lo=max([m for m in tab if m.startswith('low')],key=rank)
        control=max([lo,'ordinary'],key=rank)
        a,b=tab[hi],tab[control];extra=set(map(tuple,a['live']['small_ever']))-set(map(tuple,b['live']['small_ever']))
        others=set.union(*(set(map(tuple,tab[m]['live']['small_ever'])) for m in [lo,'ordinary']))
        unseen=set(map(tuple,a['live']['small_ever']))-others
        delta=a['live']['small_rate']-b['live']['small_rate']
        strict=(delta>=(.05 if light==50 else .10) and len(unseen)>=(2 if light==50 else 3) and
                a['host']['false_added']<=b['host']['false_added'] and a['host']['applied_in_time']>=.90*a['host']['frames'])
        out[light]=dict(best_hi=hi,best_down=lo,strongest_control=control,difference=delta,new_to_control=sorted(extra),new_to_both=sorted(unseen),
                        eligible_for_new_worlds=bool(strict),methods=tab)
    return out
if __name__=='__main__':
    phase=sys.argv[1];s=read(HERE/(phase+'-session.json'))['session']
    r=read(HERE/'receipts'/phase/(s+'-events.json'));out=aggregate(r['records'],'dev' if phase=='scale' else phase)
    write(HERE/(phase+'-result.json'),out)
