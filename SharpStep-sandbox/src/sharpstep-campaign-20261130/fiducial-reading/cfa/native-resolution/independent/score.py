"""Prespecified route-clustered inference from complete signed receipts."""
from pathlib import Path
import cv2,numpy as np,sys,json
HERE=Path(__file__).resolve().parent
import importlib.util
sp=importlib.util.spec_from_file_location('paired_primary_dev',HERE.parent/'analyze.py')
dev=importlib.util.module_from_spec(sp);sp.loader.exec_module(dev)
from paths import read,write
from metrics import ratios
MODES=['ordinary-1.5-5','ordinary-2-9','ordinary-1.5-9','ordinary-3-9']

def main():
    sid=read(HERE/'completed.json')['session'];items=read(HERE/'receipts'/(sid+'-events.json'))['records']
    specs=read(HERE/'design.json')['clips'];worlds=[s['clip_id'] for s in specs]
    assignment={w:read(HERE/'images'/w/'complete.json') for w in worlds}
    ledger=read_lines(HERE/'receipts'/(sid+'.jsonl'))
    assert len(ledger)==sum(len(e['ack']['ids']) for r in items for e in r['events'])
    counts={}
    for s in assignment.values():counts[s['status']]=counts.get(s['status'],0)+1
    result=dict(session=sid,assigned=len(specs),assigned_slots=8*len(specs),outcomes=counts,levels={})
    rng=np.random.default_rng(183971111);boot=rng.integers(len(worlds),size=(30000,len(worlds)))
    for l in [200,1000]:
        rows=[r for r in items if r['light']==l];tab={};arrays={};obj={}
        for m in MODES:
            stage={};ts=[];objects=[];acts=[];foils=[];probes=[]
            for name,it in [('all',False),('live',True)]:
                small=[];full=[];found=set();bands={k:[0,0] for k in ['under18','18to26','26to35','over35']};errors=[]
                for w in worlds:
                    r=next((v for v in rows if v['clip']==w and v['mode']==m),None)
                    if r is None:small.append([0,0]);full.append(np.zeros(18));continue
                    gt=read(HERE/'images'/w/'truth.json');events=r['events'];v=dev.terms(events,gt,it)
                    small.append([sum(k[0] for k in v['small']),sum(len(k[1]) for k in v['small'])]);full.append(v['total'])
                    found.update((w,i) for i in v['small_ever']);errors.extend(v['small_errors'])
                    for g,o,e in zip(gt,v['observed'],events):
                        for t in g:
                            if not t['eligible']:continue
                            length=t['side_px'];band='under18' if length<18 else '18to26' if length<26 else '26to35' if length<35 else 'over35'
                            bands[band][0]+=1;bands[band][1]+=t['id'] in o['useful']
                        if not it:continue
                        ts.append(e)
                        for ident in e['ack']['ids']:
                            p=next(x for x in e['outputs'] if x['id']==ident)
                            matched=next((t for t in g if not t['absent'] and t['id']==ident and
                                np.linalg.norm(np.mean(t['corner'],0)-np.mean(p['corners'],0))<=max(4,.25*t['side_px'])),None)
                            smallhit=(matched is not None and matched['eligible'] and matched['side_px']<35 and
                                       np.linalg.norm(np.array(matched['corner'])-p['corners'],axis=1).mean()<=2)
                            foil=any(t.get('foil_nearest')==ident and not t['absent'] and
                                np.linalg.norm(np.mean(t['corner'],0)-np.mean(p['corners'],0))<=max(4,.25*t['side_px']) for t in g)
                            acts.append([w,ident,bool(e['timely']),bool(matched),bool(smallhit),bool(foil)])
                S=np.array(small);T=np.sum(full,0);den,num=S.sum(axis=0)
                stage[name]=dict(small_hits=int(num),small_eligible=int(den),small_rate=float(num/den),unique_small=sorted(found),
                    all_counts=T.tolist(),total=ratios(T),byworld={w:p for w,p in zip(worlds,small)},size_bands=bands,
                    mean_small_corner_px=float(np.mean(errors)) if errors else None)
                if it:arrays[m]=S;obj[m]=found
            def pct(v):return np.quantile(v,[.5,.95,.99]).tolist()
            stage['host']=dict(assigned=8*len(specs),received=len(ts),in_time=sum(e['timely'] for e in ts),
                timing_ms=pct([(e['ack']['committed_ns']-e['arrival'])/1e6 for e in ts]),
                from_plan_ms=pct([(e['ack']['committed_ns']-e['scheduled'])/1e6 for e in ts]),
                first_small_on_time=sum(t and sh for w,i,t,valid,sh,foil in acts),false_actions=sum(not valid for w,i,t,valid,sh,foil in acts),
                false_twin_actions=sum(foil for w,i,t,valid,sh,foil in acts),additions=acts)
            tab[m]=stage
        a=MODES[0];cmp={}
        for b in MODES[1:]:
            x,y=arrays[a],arrays[b];np.testing.assert_equal(x[:,0],y[:,0])
            den=x[:,0];d=x[:,1]-y[:,1];point=float(d.sum()/den.sum())
            db=den[boot].sum(1);sample=d[boot].sum(1);ci=np.quantile(sample[db>0]/db[db>0],[.025,.975])
            ok=den>0;w=np.divide(d[ok],den[ok]);drop=[(d.sum()-v)/(den.sum()-z) for v,z in zip(d,den)]
            cmp[b]=dict(difference=point,ci95=ci.tolist(),positive_worlds=int((w>0).sum()),ties=int((w==0).sum()),loss=int((w<0).sum()),
                informative_worlds=int(ok.sum()),within_world_mean=float(w.mean()),leave_one_out=[float(min(drop)),float(max(drop))],
                gain_ids=sorted(obj[a]-obj[b]),lost_ids=sorted(obj[b]-obj[a]))
        h=tab[a]['host'];overall=tab[a]['live']['total']
        passed=all(cmp[b]['difference']>=.05 and cmp[b]['ci95'][0]>0 for b in ['ordinary-2-9','ordinary-1.5-9']) and h['in_time']>=.95*8*len(worlds) and overall['false_frames']<=.01 and h['false_actions']==0
        result['levels'][l]=dict(methods=tab,contrasts=cmp,joint_pass=bool(passed))
    write(HERE/'results.json',result)
def read_lines(p):
    return [json.loads(s) for s in p.read_text().splitlines()]
if __name__=='__main__':main()
