from physical_io import *
from collections import defaultdict
def numeric(xs):
    a=[x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(a)) if a else None
def interval(values):
    x=np.array([v for v in values if v is not None and np.isfinite(v)],float)
    if not len(x):return [None,None,None,0]
    if len(x)==1:return [x[0],None,None,1]
    idx=np.random.default_rng(864261).integers(len(x),size=(40000,len(x)))
    return [x.mean(),*np.quantile(x[idx].mean(1),[.025,.975]),len(x)]
def filters(depth):
    z=np.array(depth,float)
    return dict(all=np.ones(len(z),bool),near1=z<1,one_three=(z>=1)&(z<3),three_eight=(z>=3)&(z<8),far=z>=8,stereo=np.isfinite(z))
def average(method,refz):
    out={region+'_db':d['db'] for region,d in method['rgb'].items()}
    e=np.array(method['e']);r=100*np.array(method['ret'],float)
    for k,m in filters(refz).items():
        out[k+'_epe']=e[m].mean() if m.any() else None
        out[k+'_ret']=r[m].mean() if m.any() else None
    return out
def one(ride,crop):
    plan=read(P/'design.json')[ride];rows=[];pool=[];counts=[];stats=[];n0=0;ok=0;ids=defaultdict(int);px=defaultdict(int);by=[]
    for w in plan:
        files=[];tabs=[]
        parts=(0,1) if crop=='central' else (0,)
        name=f"{w['block']}-{w['window']}"
        for rep in parts:
            raw=read(P/'scores'/ride/(name+f'-{crop}-{rep}.json'));files.append(raw)
            tabs.append({m:average(v,raw['eligible_depth']) for m,v in raw['methods'].items()})
            stats.append(raw['stats'])
        masks=filters(files[0]['eligible_depth']);n0+=files[0]['initial_anchors'];ok+=len(files[0]['eligible_depth'])
        for k,m in masks.items():
            ids[k]+=int(m.sum())
            px[k]+=files[0]['methods']['g']['rgb'][k]['pixels']
        counts.append({k:int(m.sum()) for k,m in masks.items()})
        rows.append({m:{k:numeric([q[m][k] for q in tabs]) for k in d} for m,d in tabs[0].items()})
        pool.append({m:{k:(sum(d['rgb'][k]['sq'] for d in [f['methods'][m] for f in files])/len(files),files[0]['methods'][m]['rgb'][k]['pixels']) for k in files[0]['methods'][m]['rgb']} for m in tabs[0]})
    for b in sorted({w['block'] for w in plan}):
        rr=[v for v,w in zip(rows,plan) if w['block']==b]
        by.append({m:{k:numeric([y[m][k] for y in rr]) for k in d} for m,d in rows[0].items()})
    means={m:{k:numeric([r[m][k] for r in by]) for k in d} for m,d in by[0].items()}
    contrasts={}
    for m,b in [('select','g'),('select','s'),('select','select_zero'),('select_zero','g'),('zt_dis','g'),('zt_dis','s'),('g','network'),('s','g'),('select','photon'),('g','photon')]:
        vals={}
        for k in means[m]:
            signs=-1 if k.endswith('epe') else 1
            delta=[signs*(r[m][k]-r[b][k]) if r[m][k] is not None and r[b][k] is not None else None for r in by]
            vals[k]=interval(delta)
        for reg in filters([]):
            am=[];bm=[];nr=[];er=[];rr=[]
            for block in range(len(by)):
                ix=[i for i,w in enumerate(plan) if w['block']==block]
                am.append(sum(pool[i][m][reg][0] for i in ix));bm.append(sum(pool[i][b][reg][0] for i in ix))
                n=sum(counts[i][reg] for i in ix);nr.append(n)
                er.append(sum((rows[i][b][reg+'_epe']-rows[i][m][reg+'_epe'])*counts[i][reg] for i in ix if counts[i][reg]))
                rr.append(sum((rows[i][m][reg+'_ret']-rows[i][b][reg+'_ret'])*counts[i][reg] for i in ix if counts[i][reg]))
            idx=np.random.default_rng(864261).integers(len(by),size=(40000,len(by)))
            def ratio(a,b,db=False):
                a=np.array(a);b=np.array(b)
                if b.sum()==0 or (db and a.sum()==0):return [None,None,None,0]
                count=int(np.count_nonzero(b))
                if count<2:return [(10*np.log10(a.sum()/b.sum()) if db else a.sum()/b.sum()),None,None,count]
                den=b[idx].sum(1);num=a[idx].sum(1);mask=(den!=0)&((num>0) if db else True)
                fun=(lambda q:10*np.log10(q)) if db else (lambda q:q)
                boot=fun(num[mask]/den[mask])
                return [fun(a.sum()/b.sum()),*np.quantile(boot,[.025,.975]),np.count_nonzero(b)]
            vals[reg+'_pooled']=ratio(bm,am,True);vals[reg+'_id_epe']=ratio(er,nr);vals[reg+'_id_ret']=ratio(rr,nr)
        contrasts[m+'-'+b]=vals
    log=dict(total_windows=len(plan),block_count=len(by),initial_points=n0,clean_tracked=ok,ids=ids,windows_with_id={k:sum(c[k]>0 for c in counts) for k in ids},pixel_counts=px,
             pixel_fraction={k:v/px['all'] for k,v in px.items()},stats={k:numeric([a[k] for a in stats]) for k in stats[0]},
             means=means,contrasts=contrasts,by_block=by)
    return log
if __name__=='__main__':
    ride=sys.argv[1]
    result={crop:one(ride,crop) for crop in ('central','lower')};write(P/(ride+'-results.json'),result)
    for crop,z in result.items():
        print(crop,'coverage',z['ids'],z['pixel_fraction'])
        for pair in ('select-g','select-s','select-select_zero','zt_dis-g'):
            print(pair,{k:z['contrasts'][pair][k] for k in ('all_db','all_pooled','near1_db','near1_epe','near1_id_epe','all_epe')})
