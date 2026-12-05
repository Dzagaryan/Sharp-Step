from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from summary import *
def main():
    allclips=read(D/'design.json')['clips'];names=[s['clip_id'] for s in allclips];modes=['g','s','select','zt_dis']
    assert all((D/'scores'/s/'complete.json').exists() for s in names)
    per=[];coverage=[];geom=[]
    for key in names:
        slots=read(D/'scores'/key/'complete.json')['windows'];rows=[];counts=[];trace={}
        for st in slots:
            info=read(D/'scores'/key/f'{st}.json');v=info['rows'];geom.append(info['geom'])
            rows.append({m:flatten(d) for m,d in v.items()})
            n=v['g']['n'];count=len(v['g']['e'])-n;counts.append([n,count])
            for m in modes:
                arm=v[m];tr=trace.setdefault(m,dict(epe=[],ret=[],sq=0,pixel=0))
                tr['epe']+=arm['e'][n:];tr['ret']+=arm['ret'][n:]
                met=arm['local']['all'];tr['sq']+=met['sq'];tr['pixel']+=3*met['pixels']
        rr={} if not rows else {m:{k:avg([w[m][k] for w in rows]) for k in a} for m,a in rows[0].items()}
        per.append(dict(key=key,rows=rr,pool=trace,windows=slots));coverage.append(counts)
    keys=next(r['rows']['g'] for r in per if r['rows']);cmp={}
    for m,b in [('select','g'),('select','s'),('zt_dis','g'),('zt_dis','s'),('s','g')]:
        table={}
        for k in keys:
            delta=[]
            for r in per:
                if r['rows'] and r['rows'][m][k] is not None and r['rows'][b][k] is not None:
                    d=r['rows'][m][k]-r['rows'][b][k];delta.append(-d if k.endswith('epe') else d)
                else:delta.append(None)
            table[k]=one_result(delta)
            if k in ('all_db','near_epe'):table[k+'_assigned_zero']=one_result([0. if x is None else x for x in delta])
        valid=[r for r in per if r['rows']];rng=np.random.default_rng(216488);idx=rng.integers(len(valid),size=(60000,len(valid)))
        a1=np.array([r['pool'][m]['sq'] for r in valid]);b1=np.array([r['pool'][b]['sq'] for r in valid])
        pool=10*np.log10(b1.sum()/a1.sum());bs=10*np.log10(b1[idx].sum(1)/a1[idx].sum(1))
        table['pooled']=[pool,*np.quantile(bs,[.025,.975]),len(valid)]
        count=np.array([len(r['pool'][m]['epe']) for r in valid]);n=count.sum()
        for field in ('ret','epe'):
            sign=100 if field=='ret' else -1
            d=np.array([sign*(np.sum(r['pool'][m][field])-np.sum(r['pool'][b][field])) for r in valid])
            bs=d[idx].sum(1)/np.maximum(1,count[idx].sum(1))
            table['near_id_pooled_'+field]=[float(d.sum()/n),*np.quantile(bs,[.025,.975]),int(n)]
        min5=[(-r['rows'][m]['near_epe']+r['rows'][b]['near_epe']) for r in valid if len(r['pool'][m]['epe'])>=5]
        table['near_epe_at_least5_ids']=one_result(min5)
        cmp[m+'-'+b]=table
    med={k:avg([r.get(k) for r in geom]) for k in geom[0]}
    means={m:{k:avg([r['rows'][m][k] for r in per if r['rows']]) for k in keys} for m in modes}
    write(D/'results.json',dict(coverage=coverage,by_route=per,comparisons=cmp,means=means,geometry=med))
    for k,t in cmp.items():print(k,{f:np.round(t[f][:3],3) for f in ('all_db','pooled','near1_db','near_epe','near_ret','near_id_pooled_epe','near_id_pooled_ret')})
if __name__=='__main__':main()
