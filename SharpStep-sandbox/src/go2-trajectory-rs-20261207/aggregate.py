from collections import defaultdict
import csv,json,sys
import numpy as np
from camera import ROOT,GROUPS
from metrics import METRICS,summary,summarize_means
from rectify import RS
HEAD=('sensors','commands','gain','lo','hi','pct','pctlo','pcthi')
def write(name,items):
    if not items:raise ValueError(name)
    p=ROOT/'tables';p.mkdir(exist_ok=True)
    with (p/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def addstats(out,record,metrics,values):
    for m,v in zip(metrics,values):out.append(dict(**record,metric=m,**dict(zip(HEAD,map(float,v)))))
def counts_masks(c):
    return {'all':np.ones(len(c),bool),'imu0':c[:,1]==0,'imu1':c[:,1]==1,'imu2+':c[:,1]>=2,
            'no_sensor_delivery':c[:,3]+c[:,7]+c[:,11]==0,
            'no_sensor_measured':c[:,0]+c[:,4]+c[:,8]==0,
            'delayed_preopen':c[:,2]+c[:,6]+c[:,10]>0,'plan_received':c[:,16]==1}
def rates():
    rf=ROOT/'rates';sp=json.loads((rf/'grid.json').read_text());assert len(sp)==504
    names=json.loads((ROOT/'selection.json').read_text())['top3'];rows=[];cells=[];overall=[];paired=[]
    cache={};acc={};counts_by=[]
    for i,s in enumerate(sp):
        exp=s['exp']
        if exp not in cache:
            with np.load(rf/f'ids-{exp}.npz') as z:rt=z['route'];ct=z['center'];groups=z['groups']
            fam=np.array([int(k[:2]) for k in rt]);cache[exp]=(rt,ct,fam,groups)
        rt,ct,fam,groups=cache[exp]
        with np.load(rf/f'{i:03}.npz') as z:
            err=z['mse'];c=z['counts']
            assert list(z['models'])==names and np.isfinite(err).all()
        masks=counts_masks(c)
        counts_by.append(dict(id=i,**s,n=len(fam),**{k:int(v.sum()) for k,v in masks.items()}))
        for label,valid in masks.items():
            n=int(valid.sum())
            if not n:continue
            for j,name in enumerate(names):
                st=summary(fam[valid],err[j,0,valid],err[j,1,valid])
                common=dict(id=i,**s,bin=label,model=name,frames=n,families=len(np.unique(fam[valid])),routes=len(set(rt[valid])))
                addstats(cells,common,METRICS,st)
        # Within each physical frame/actual exposure/poll, average multiple visits to each bin;
        # equalise frames before comparing gain between bins.
        for label,v in masks.items():
            key=(exp,s['cmd'],label)
            if key not in acc:acc[key]=[np.zeros_like(err,dtype='f8'),np.zeros(len(c),'i4')]
            sums,ns=acc[key];sums[:,:,v]+=err[:,:,v];ns[v]+=1
    write('rate-cells.csv',cells);write('rate-counts.csv',counts_by)
    for label in ('all','imu0','imu1','imu2+','no_sensor_delivery','no_sensor_measured','plan_received','delayed_preopen'):
        split={k:[] for k in GROUPS};family_groups={k:[] for k in GROUPS}
        for (exp,cmd,b),(a,n) in acc.items():
            if b!=label:continue
            rt,ct,fa,gr=cache[exp];a=a/np.maximum(n,1)[None,None,:,None]
            for j,g in enumerate(GROUPS):
                v=(n>0)&gr[:,j]
                if v.any():
                    split[g].append(a[:,:,v]);family_groups[g].append(fa[v])
        for g,blocks in split.items():
            if not blocks:continue
            a=np.concatenate(blocks,2);f=np.concatenate(family_groups[g])
            for j,model in enumerate(names):
                addstats(overall,dict(bin=label,group=g,model=model,frame_exposure_clocks=len(f),families=len(set(f))),METRICS,summary(f,a[j,0],a[j,1]))
    for a0,b0 in [('imu0','imu1'),('imu0','imu2+'),('no_sensor_delivery','imu2+')]:
        fblocks=[];scores=[]
        for (exp,cmd,label),(A,n) in acc.items():
            if label!=a0 or (exp,cmd,b0) not in acc:continue
            B,m=acc[exp,cmd,b0];valid=(n>0)&(m>0)
            if valid.any():
                fblocks.append(cache[exp][2][valid]);scores.append(np.stack((A[:,:,valid]/n[valid,None],B[:,:,valid]/m[valid,None])))
        fam=np.concatenate(fblocks);scores=np.concatenate(scores,3)
        for j,model in enumerate(names):
            # For each family, compute RMSE improvement in matching conditions, then bootstrap gain difference.
            groups=np.stack([np.sqrt(scores[:,j][:,:,fam==i].mean(2)) for i in np.unique(fam)])
            gains=groups[:,:,0]-groups[:,:,1];st=summarize_means(gains[:,0],gains[:,1])
            for m,row in zip(METRICS,st):
                paired.append(dict(a=a0,b=b0,model=model,metric=m,matched=len(fam),families=len(set(fam)),gain_a=row[0],gain_b=row[1],delta=row[2],lo=row[3],hi=row[4]))
    write('rate-bins.csv',overall);write('rate-matched.csv',paired)
def rectification():
    folder=ROOT/'rectification';sel=json.loads((folder/'selection.json').read_text());cut=sel['threshold']
    masks={};roster={}
    for s in ('val','test'):
        ids=np.genfromtxt(ROOT/'arrays_causal'/s/'ids.csv',dtype=None,encoding='utf8',delimiter=',',names=True)
        with np.load(ROOT/'scores'/s/'roster.npz') as z:gs=z['masks']
        for k,r,mask in zip(ids['route'][ids['lead']==8],ids['center'][ids['lead']==8],gs[ids['lead']==8]):
            roster[k,r]=mask
    blocks=defaultdict(list);frames=defaultdict(dict);hist=0
    for p in sorted((folder/'test').glob('*.csv')):
        k=p.stem;hist=hist+np.load(folder/'test'/f'{k}-hist.npy')
        with p.open() as f:
            for r in csv.DictReader(f):
                t=int(r['center']);name=r['method'];path=r['path'];depth=r['depth'];family=int(k[:2])
                key=(name,path,depth)
                blocks[key].append((family,t,r['route'],r))
                frames[key][k,t]=float(r['error'])
    out=[];diff=[];mods=[]
    for (name,path,depth),data in blocks.items():
        f=np.array([v[0] for v in data]);times=np.array([v[1] for v in data]);keys=[(v[2],v[1]) for v in data]
        gr=np.vstack([roster[key] for key in keys]);D={col:np.array([float(v[3][col]) for v in data]) for col in ('error','raw','p95_frame','visible','near_n','far_n','near_sum','far_sum','coverage','rgb_mse')}
        for j,g in enumerate(GROUPS):
            v=gr[:,j]
            if not v.any():continue
            st=summary(f[v],D['raw'][v],D['error'][v],False)[0]
            fm=lambda x:float(np.mean([np.mean(x[v&(f==i)]) for i in set(f[v])]))
            row=dict(name=name,path=path,depth=depth,group=g,n=int(v.sum()),families=len(set(f[v])),routes=len(set(k for (k,_),b in zip(keys,v) if b)),p95_mean=fm(D['p95_frame']),detect=fm(D['error']>cut),raw_detect=fm(D['raw']>cut),near=D['near_sum'][v].sum()/max(1,D['near_n'][v].sum()),far=D['far_sum'][v].sum()/max(1,D['far_n'][v].sum()),coverage=fm(D['coverage']),rgb_mse=fm(D['rgb_mse']),raw=st[0],error=st[1],gain=st[2],lo=st[3],hi=st[4],pct=st[5],pctlo=st[6],pcthi=st[7],p95_sample_lo='',p95_sample_hi='')
            if g=='all':
                counts=hist[('best','true','worst').index(path),('truth','stereo').index(depth),RS.index(name)]
                q=np.searchsorted(np.cumsum(counts),.95*counts.sum());row.update(p95_sample_lo=q*.02,p95_sample_hi=(q+1)*.02)
            out.append(row)
            if path in ('best','worst'):
                gold=np.array([frames[name,'true',depth][key] for key in keys])
                st=summary(f[v],D['error'][v],gold[v],False)[0]
                diff.append(dict(name=name,pred=path,depth=depth,group=g,n=int(v.sum()),families=len(set(f[v])),pred_error=st[0],true_error=st[1],gain=st[2],lo=st[3],hi=st[4],pct=st[5]))
            if name in RS[5:]:
                baseline=RS[RS.index(name)-5];parent=np.array([frames[baseline,path,depth][key] for key in keys])
                st=summary(f[v],parent[v],D['error'][v],False)[0]
                mods.append(dict(parent=baseline,variant=name,path=path,depth=depth,group=g,gain=st[2],lo=st[3],hi=st[4]))
    write('rs.csv',out);write('rs-oracle.csv',diff);write('rs-variants.csv',mods)
if __name__=='__main__':
    for job in sys.argv[1:]:{'rates':rates,'rs':rectification}[job]()
