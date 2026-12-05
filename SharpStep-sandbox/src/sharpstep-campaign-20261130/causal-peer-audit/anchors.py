"""Secondary predefined no-fit substitution after finding that pure gyro_visual outranked sibling ridge by 0.009 px."""
from landmarks import *
def analyze(phase):
    ds,_=data(phase);dev=ds if phase=='dev' else data('dev')[0]
    w=read(CMD/'selection.json')['-20_55']['model'];resp=read(CMD/'conditional-weights.json')['-20_55'];rout={}
    for k,g in ds.items():
        tr={j:v for j,v in dev.items() if phase!='dev' or j!=k};c,_=fit_phys(tr,55);J=jac(g[0]['uv']);D=J@c
        prs={};u=np.array([r['u'] for r in g]);common=np.logical_and.reduce([r['valid'][55] for r in g])
        for pp in ([1/3]*3,[.8,.1,.1],[.2,.4,.4]):
            p=np.array(pp);idx=np.argsort(u);med=u[idx][np.searchsorted(np.cumsum(p[idx]),.5)];mu=u@p
            rows=[]
            for r in g:
                x=r['x'];dose=r['u'];mask=r['valid'][55];goal=r['goals'][55];gyro=r['base'][2];ridge=r['base'][-1]+w['ym']+np.clip((x-w['xm'])/w['scale'],-8,8)@w['w']
                feat=np.column_stack((np.ones(len(x)),(x[:,:2]-MID)/100,x[:,11:23],x[:,23:47],x[:,47:51]/100))
                learned=np.clip(feat*dose/resp['scale'],-8,8)@resp['coef']
                def value(pred):
                    err=np.linalg.norm(pred-goal,axis=1)*.5
                    return [err[mask].mean(),err[common].mean()]
                rows.append(np.array([value(method) for method in (gyro,gyro+learned,gyro+D*dose,ridge+learned,ridge+D*dose,
                    ridge+D*mu,ridge+D*med)]))
            prs[str(pp)]=np.average(rows,axis=0,weights=p).tolist()
        rout[k]=prs
    labels=('gyro','gyro_learn','gyro_3','ridge_learn','ridge_3','mean_prior','median_prior')
    res={}
    for p in next(iter(rout.values())):
        v=np.array([r[p] for r in rout.values()]);res[p]={'absolute':{l:stats(v[:,i,0]) for i,l in enumerate(labels)},
          'gains':{str((b,a)):stats(v[:,b,0]-v[:,a,0]) for b,a in [(0,1),(0,2),(3,2),(2,1),(5,4),(6,4)]}}
    save(HERE/(phase+'-anchors.json'),res)
if __name__=='__main__':analyze(sys.argv[1])
