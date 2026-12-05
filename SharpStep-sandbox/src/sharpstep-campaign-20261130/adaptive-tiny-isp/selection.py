from models import *
from collections import defaultdict
import csv
def ps(a,gt):
    e=np.mean((a.astype('f4')-gt)**2,dtype='f8')
    return float(10*np.log10(65025/max(1e-8,e)))
def choose():
    rt=Runtime();tables=read(D/'tables.json');rows=[];agg=defaultdict(list)
    for key,group,f,p in inputs('val'):
        with np.load(p) as ar:
            buf=pack(ar['raw']);gt=ar['sharp'];mask=ar['area'] if 'area' in ar else np.zeros(gt.shape[:2],'u1')
        w=rt.output(buf,'wiener');code=rt.features(buf)
        bank={k:rt.output(buf,k) for k in ('mhc','old','refit')};bank['wiener']=w
        z={k:ps(v,gt) for k,v in bank.items()}
        for k in ('old','refit'):
            a=bank[k]
            for i in range(17):
                n=f'{k}-fix-{i:02}';z[n]=ps(pixblend(a,w,4*i),gt)
            for tag in ('local','color','full'):
                n=k+'-'+tag;look=np.array(tables[n],'u1');alpha=np.repeat(np.repeat(look[code],2,0),2,1)[:,:,None].astype('i4')
                mixed=pixblend(a,w,alpha);z[n]=ps(mixed,gt)
                if f==0 and key=='0031':
                    np.testing.assert_array_equal(mixed,rt.output(buf,'conditional',k,look))
            diff=cells(a.astype('f4')-w);r=cells(gt.astype('f4')-w)
            alpha=np.clip((r*diff).sum(2)/np.maximum(.00001,(diff*diff).sum(2)),0,1)
            rem=r-alpha[:,:,None]*diff
            z[k+'-oracle-cell']=10*np.log10(65025/max(1e-8,(rem*rem).mean()))
            z[k+'-oracle-frame']=max(z[k],z['wiener'])
        rows.append(dict(key=key,group=group,frame=f,**z))
        for name,db in z.items():agg[group,name].append(db)
    rt.close();assert len(rows)==15*3*6
    with (D/'val.csv').open('w') as stream:wr=csv.DictWriter(stream,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    names=list(z);groups={n:{g:float(np.mean(agg[g,n])) for g in GROUPS} for n in names}
    avg={n:np.mean(list(g.values())) for n,g in groups.items()}
    select=lambda ns:max(ns,key=lambda n:avg[n])
    bestfix={k:select([n for n in names if n.startswith(k+'-fix-')]) for k in ('old','refit')}
    bestglobal=select(bestfix.values());bestplain=select(['old','refit','wiener'])
    bestcond=select([k+'-'+t for k in ('old','refit') for t in ('local','color','full')])
    legacy=select(['old','wiener'])
    def gate(n):
        dif={g:groups[n][g]-max(groups['old'][g],groups['wiener'][g]) for g in GROUPS}
        return dict(macro_gain=avg[n]-avg[legacy],min_domain_gain=min(dif.values()),domains=dif,passed=bool(avg[n]-avg[legacy]>=.2 and min(dif.values())>=-.10))
    simple=[n for n in [bestplain,*bestfix.values()] if gate(n)['passed']]
    cond=gate(bestcond)['passed'] and avg[bestcond]>=max(avg[bestglobal],avg[bestplain])+.10
    chosen=bestcond if cond else None
    if chosen is None and simple:
        chosen=select(simple)
        if bestplain in simple and avg[chosen]-avg[bestplain]<.10:chosen=bestplain
    model=dict(choice=chosen,pass_gate=chosen is not None,conditional=bestcond,global_mix=bestglobal,eligible_cond=bool(cond),best_fixed=bestfix,
        best_plain=bestplain,legacy=legacy,macro={n:float(avg[n]) for n in names},group=groups,gates={n:gate(n) for n in set([bestcond,bestglobal,bestplain,*bestfix.values()])})
    write(D/'selection.json',model)
    print(chosen,{n:{g:round(db,3) for g,db in groups[n].items()} for n in [legacy,'old','wiener','refit',bestcond,bestglobal]})
if __name__=='__main__':choose()
