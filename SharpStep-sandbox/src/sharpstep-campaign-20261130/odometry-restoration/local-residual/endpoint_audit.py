from summary import *
def endpoint(folder,names,pair):
    a,b=pair;rows=[];nw=0
    for key in names:
        diffs=[];nd=[]
        for start in (38,98):
            y=read(P/folder/key/f'{start}.json')['rows']
            aa,bb=y[a],y[b];n=aa['n'];e=np.array(bb['e'][n:])-aa['e'][n:]
            r=100*(np.array(aa['ret'][n:],float)-bb['ret'][n:])
            if len(e):
                diffs.extend(zip(e.tolist(),r.tolist()));nw+=1
                nd.append({'n':len(e),'epe':e.mean(),'ret':r.mean()})
        rows.append(dict(key=key,diffs=diffs,windows=nd))
    count=np.array([len(r['diffs']) for r in rows]);ok=count>0
    sums=np.array([np.sum(r['diffs'],axis=0) if r['diffs'] else [0.,0.] for r in rows])
    rng=np.random.default_rng(216488);idx=rng.integers(len(count),size=(40000,len(count)))
    bs=sums[idx].sum(1)/count[idx].sum(1)[:,None]
    full=sums.sum(0)/count.sum()
    keep5=np.where(count>=5)[0]
    v=np.array([np.mean([w['epe'] for w in rows[j]['windows']]) for j in keep5])
    return dict(n=int(count.sum()),n_windows=nw,n_routes=int(ok.sum()),n_routes_min5=len(v),per_route_n=count.tolist(),
      id_pooled=[full.tolist(),*np.quantile(bs,[.025,.975],axis=0).tolist()],at_least5_epe=one_result(v),
      by_route=[{k:v for k,v in r.items() if k!='diffs'} for r in rows])
if __name__=='__main__':
    phase=sys.argv[1]
    names=[r['clip_id'] for r in (specs()[:15] if phase=='train' else specs()[30:45])]
    m=sys.argv[2];w=endpoint(phase,names,(m,'g'));write(P/(phase+'-'+m+'-points.json'),w)
    print({k:v for k,v in w.items() if k!='by_route'})
