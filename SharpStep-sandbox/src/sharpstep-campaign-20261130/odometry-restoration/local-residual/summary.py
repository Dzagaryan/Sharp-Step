from analyze_geometry import *
def flatten(arm):
    n=arm['n'];e=np.array(arm['e']);ret=np.array(arm['ret'])
    out={k+'_db':v['db'] for k,v in arm['local'].items()}
    for reg,sl in [('all',slice(0,n)),('near',slice(n,None))]:
        for label,x in [('epe',e),('ret',ret*100.)]:
            out[reg+'_'+label]=x[sl].mean() if len(e[sl]) else None
    return out
def one_result(x):
    y=np.array([v for v in x if v is not None and np.isfinite(v)],float)
    if not len(y):return [None,None,None,0]
    idx=np.random.default_rng(614325).integers(len(y),size=(40000,len(y)))
    return [y.mean(),*np.quantile(y[idx].mean(1),[.025,.975]),len(y)]
def avg(x):
    y=[v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(y)) if y else None
def summarize(folder,clipnames,pairs,extra=False):
    overall=[];coverage=[];geom=[]
    for key in clipnames:
        raw=[read(P/folder/key/f'{t}.json') for t in (38,98)]
        arms=[r['rows'] for r in raw]
        q=[[r['n'],len(r['e'])-r['n']] for r in [next(iter(a.values())) for a in arms]]
        coverage.append(q)
        one=[]
        for a in arms:one.append({m:flatten(d) for m,d in a.items()})
        overall.append({m:{k:avg([w[m][k] for w in one]) for k in d} for m,d in one[0].items()})
        geom.extend([r.get('geom',{}) for r in raw])
    means={m:{k:avg([r[m][k] for r in overall]) for k in d} for m,d in overall[0].items()}
    contrasts={}
    keyfields=next(iter(means.values()))
    def paired(r,a,b,k):
        x,y=r[a][k],r[b][k]
        return None if x is None or y is None else ((y-x) if k.endswith('epe') else (x-y))
    for a,b in pairs:
        contrasts[a+'-'+b]={k:one_result([paired(r,a,b,k) for r in overall]) for k in keyfields}
    if extra:
        for i,axis in enumerate(('pose','depth','visibility')):
            pair=[]
            for bits in itertools.product('01',repeat=3):
                if bits[i]=='0':
                    altered=list(bits);altered[i]='1';pair.append((''.join(altered),''.join(bits)))
            contrasts['factor_'+axis]={k:one_result([avg([paired(r,a,b,k) for a,b in pair]) for r in overall]) for k in keyfields}
    geo={k:avg([r.get(k) for r in geom]) for k in geom[0]}
    result=dict(means=means,contrasts=contrasts,coverage=coverage,by_route=overall,geom=geo)
    write(P/(folder+'-summary.json'),result)
    return result
if __name__=='__main__':
    pairs=[('111','g'),('111','s'),('000','g'),('000','s'),('111','000'),('111','011'),('111','101'),('111','110'),('t11','011'),('r11','011'),('s','g')]
    summary=summarize('factor',[r['clip_id'] for r in specs()[30:45]],pairs,True)
    for k,v in summary['contrasts'].items():
        print(k,{m:np.round(v[m][:3],3) for m in ['all_db','near1_db','near_epe','near_ret']})
