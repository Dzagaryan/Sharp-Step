"""Dedicated route-paired compare for the ordinary two-window detector and simultaneously retimed controls."""
from pathlib import Path
import numpy as np,sys,json,importlib.util
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('paired_primary_dev',HERE.parent/'analyze.py')
dev=importlib.util.module_from_spec(sp);sp.loader.exec_module(dev)
from paths import read,write
from metrics import ratios
def main():
    sid=read(HERE/'multi-completed.json')['session'];items=read(HERE/'multi-receipts'/(sid+'-events.json'))['records']
    specs=read(HERE/'design.json')['clips'];worlds=[s['clip_id'] for s in specs];out={}
    boot=np.random.default_rng(183971111).integers(len(worlds),size=(30000,len(worlds)))
    for l in [200,1000]:
        rows=[r for r in items if r['light']==l];tab={};ind={}
        for m in ['ordinary-1.5-multi','ordinary-1.5-5','ordinary-2-9']:
            table={};rr=[r for r in rows if r['mode']==m];events=[e for r in rr for e in r['events']]
            actions=[]
            for r in rr:
                gt=read(HERE/'images'/r['clip']/'truth.json')
                for e,g in zip(r['events'],gt):
                    for i in e['ack']['ids']:
                        p=next(x for x in e['outputs'] if x['id']==i)
                        anyhit=next((x for x in g if not x['absent'] and x['id']==i and
                                np.linalg.norm(np.mean(x['corner'],0)-np.mean(p['corners'],0))<=max(4,.25*x['side_px'])),None)
                        actions.append([r['clip'],i,bool(e['timely']),anyhit is not None,bool(anyhit is not None and
                              anyhit['side_px']<35 and anyhit['eligible'] and np.linalg.norm(np.array(anyhit['corner'])-p['corners'],axis=1).mean()<=2)])
            for stage,live in [('all',False),('live',True)]:
                vec=[];full=[];found=[]
                for w in worlds:
                    r=next((r for r in rr if r['clip']==w),None)
                    if r is None:vec.append([0,0]);full.append(np.zeros(18));continue
                    gt=read(HERE/'images'/w/'truth.json');st=dev.terms(r['events'],gt,live);full.append(st['total'])
                    vec.append([sum(k[0] for k in st['small']),sum(len(k[1]) for k in st['small'])]);found.extend([[w,i] for i in st['small_ever']])
                arr=np.array(vec);den,num=arr.sum(0);tot=np.sum(full,0)
                table[stage]=dict(small_hits=int(num),small_eligible=int(den),small_rate=float(num/den),
                                  all_counts=tot.tolist(),total=ratios(tot),small_ever=found,by_world=vec)
                if live:ind[m]=(arr,np.array(full))
            table['host']=dict(in_time=sum(e['timely'] for e in events),received=len(events),assigned=len(worlds)*8,
                raw_to_commit_ms=np.quantile([(e['ack']['committed_ns']-e['arrival'])/1e6 for e in events],[.5,.95,.99]).tolist(),
                first_small_on_time=sum(t and sh for w,i,t,v,sh in actions),false_actions=sum(not v for w,i,t,v,sh in actions),ledger=actions)
            tab[m]=table
        a='ordinary-1.5-multi';cont={}
        for b in ['ordinary-1.5-5','ordinary-2-9']:
            contrasts={}
            for name,col in [('small',0),('all',1)]:
                x,y=ind[a][col],ind[b][col];den=x[:,0];np.testing.assert_equal(den,y[:,0])
                diff=x[:,1]-y[:,1];db=den[boot].sum(1);ratio=diff[boot].sum(1)[db>0]/db[db>0]
                contrasts[name]=dict(difference=float(diff.sum()/den.sum()),ci95=np.quantile(ratio,[.025,.975]).tolist(),
                    winning_worlds=int((diff[den>0]>0).sum()),ties=int((diff[den>0]==0).sum()),loss=int((diff[den>0]<0).sum()))
            cont[b]=contrasts
        out[l]=dict(methods=tab,contrasts=cont)
    write(HERE/'multi-results.json',out)
if __name__=='__main__':main()
