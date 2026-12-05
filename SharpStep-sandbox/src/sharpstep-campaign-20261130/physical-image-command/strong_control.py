from prediction import *
from analyze import ci
def inp(d):return np.column_stack((d['xstate'],d['xvis']))
def crop(d,kind):
    cmd=d[kind][:,:12];c=cmd.reshape(-1,4,3);v=c[:,-1];dv=v-c[:,0]
    return np.column_stack((cmd,dv,c[:,1:].reshape(-1,9)-c[:,:-1].reshape(-1,9),v*abs(v),v*d['xvis'][:,-3:-2].clip(-5,5)))
def merge(d,y):
    a=y.reshape(len(y),8,2);return d['xy']+d['base']+np.einsum('tni,tij->tnj',d['basis'],a)
def basic(ds):
    mdl=fit(ds,'body','linear2');return mdl
def train(ds,base,control,lam=.10):
    xx=[];yy=[]
    for d in ds:
        k=d['valid']&d['hascmd']&(d['mask'].sum(1)>=8);y=make_target(d,'body')
        x=inp(d);cmd=crop(d,'cmd')
        if control=='res':y-=base.predict(x);x=cmd
        elif control=='direct':x=np.column_stack((x,cmd))
        xx.append(x[k]);yy.append(y[k])
    xx=np.concatenate(xx);yy=np.concatenate(yy)
    return make_pipeline(StandardScaler(),Clip(),Ridge(alpha=lam*len(xx),solver='cholesky')).fit(xx,yy)
def out(d,base,other,kind='res',scale=1.,packet='cmd'):
    b=base.predict(inp(d))
    if kind=='res':y=b+scale*other.predict(crop(d,packet))
    elif kind=='direct':y=other.predict(np.column_stack((inp(d),crop(d,packet))))
    elif kind=='conditional':y=other.predict(inp(d))
    else:y=b.copy()
    y[~d['hascmd']]=b[~d['hascmd']]
    return merge(d,y)
def main():
    bind(0);ds=[load(t,'pre50') for t in SPEC['train']];scores={}
    for i,d in enumerate(ds):
        trainset=[u for j,u in enumerate(ds) if i!=j];base=basic(trainset)
        for reg in (.03,.30,1.):
            res=train(trainset,base,'res',reg)
            for k in (0.,.25,.5,1.,1.5):
                p=out(d,base,res,scale=k);e,_=errors(d,p);scores.setdefault((reg,k),[]).append(e[d['valid']].mean())
    reg,k=min(scores,key=lambda a:np.mean(scores[a]));base=basic(ds);res=train(ds,base,'res',reg);dr=train(ds,base,'direct');co=train(ds,base,'conditional')
    write(P/'strong-frozen.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),regularization=reg,scale=k,cv={str(z):v for z,v in scores.items()}))
    results={}
    for tag in SPEC['holdout']:
        d=load(tag,'pre50');methods={}
        for name,mdl,how,factor,packet in [('body',base,'body',1,'cmd'),('matched_available',co,'conditional',1,'cmd'),('direct',dr,'direct',1,'cmd'),('direct_swap',dr,'direct',1,'shuf'),('residual',res,'res',k,'cmd'),('residual_swap',res,'res',k,'shuf')]:
            p=out(d,base,mdl,how,factor,packet);e,_=errors(d,p);methods[name]=[(e[g&d['valid']].mean() if (g&d['valid']).any() else None) for g in (np.ones(len(e),bool),d['change'],d['change']&d['after'])]
        results[tag]=methods
    refs=['body','matched_available','direct_swap','residual_swap'];cts={}
    for arm in ('direct','residual'):
        cts[arm]={b:[ci([d[b][k]-d[arm][k] if d[b][k] is not None else None for d in results.values()]) for k in range(3)] for b in refs}
    write(P/'strong-results.json',dict(by_route=results,contrasts=cts,groups=['all','changed','changed_after_last']))
if __name__=='__main__':main()
