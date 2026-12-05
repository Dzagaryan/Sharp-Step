from samples import *
def ci(v):
    x=np.asarray(v,dtype='f8');rng=np.random.default_rng(81462);idx=rng.integers(len(x),size=(40000,len(x)))
    return [float(x.mean()),*np.quantile(x[idx].mean(1),[.025,.975]),len(x)]
def ratio_ci(a,b):
    a=np.asarray(a,'f8');b=np.asarray(b,'f8');idx=np.random.default_rng(81462).integers(len(a),size=(40000,len(a)));r=10*np.log10(b.sum()/a.sum())
    z=10*np.log10(b[idx].sum(1)/a[idx].sum(1));return [r,*np.quantile(z,[.025,.975]),len(a)]
def metrics(v):
    a=dict(db=v['rgb']['db'][0],crop=v['rgb']['db'][1],sse=v['sse'],site_sse=v['site_sse'],missing_sse=v['missing_sse'],first=v['frame_psnr'][0],history=np.mean(v['frame_psnr'][1:]),saturated_history=np.mean(v['frame_psnr'][3:]),chroma=v['chroma_rmse'],edge=v['first_frame_edge_rmse'])
    for k,t in v.get('tracks',{}).items():
        a['epe_'+k]=t['all']['epe'];a['ret_'+k]=t['all']['ret']
    return a
def aggregate(folder,keys):
    level={}
    for l,ms in LEVELS:
        routes={}
        for route in keys:
            rr=[read(p)['results'][str(l)] for p in sorted((folder/route).glob('*json'))]
            if len(rr)!=2:raise ValueError((route,len(rr)))
            methods={}
            for arm in rr[0]:
                v=[metrics(d[arm]) for d in rr];methods[arm]={k:float(np.mean([x[k] for x in v])) for k in v[0]}
            routes[route]=methods
        means={a:{m:float(np.mean([r[a][m] for r in routes.values()])) for m in next(iter(routes.values()))[a]} for a in next(iter(routes.values()))}
        contrast={}
        for a,b in [('raw','base'),('rgb','base'),('raw','rgb'),('raw','raw_on_rgb'),('rgb','rgb_on_raw'),('raw','raw_no_history'),('rgb','rgb_no_history'),('raw_on_rgb','base')]:
            if a not in means or b not in means:continue
            u={}
            for m in set(means[a])&set(means[b]):
                aa=[r[a][m] for r in routes.values()];bb=[r[b][m] for r in routes.values()]
                if m in ('sse','site_sse','missing_sse'):u[m]=ratio_ci(aa,bb)
                else:
                    sign=-1 if m in ('chroma','edge') or m.startswith('epe') else 1
                    u[m]=ci(sign*(np.array(aa)-np.array(bb)))
            contrast[a+' vs '+b]=u
        level[str(l)]=dict(means=means,contrasts=contrast,by_route=routes)
    return level
if __name__=='__main__':
    source=HERE/'val';keys=[d['clip_id'] for d in read(SRC/'design.json')['clips'][30:]]
    while len(list(source.glob('*/*.json')))<30:time.sleep(.5)
    result=aggregate(source,keys);write(HERE/'validation.json',result)
    for k in ('1000','200','50'):
        for name in ('raw vs base','rgb vs base','raw vs rgb','raw vs raw_on_rgb'):
            d=result[k]['contrasts'][name];print(k,name,np.round(d['db'][:3],4),np.round(d['sse'][:3],4),np.round(d.get('epe_gaussian',[0,0,0])[:3],4),flush=True)
