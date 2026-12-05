from shared import *
import sys,time
sys.path.insert(0,str(OLD))
from layout import labels
from models import inputs,cells,Runtime,localgroups
def refit():
    normal=np.zeros((15,101,101));target=np.zeros((15,101,12));counts=np.zeros(15,'i8')
    for key,group,f,p in inputs('train'):
        with np.load(p) as ar:
            c=cells(np.clip(np.rint((ar['raw'].astype('f4')-128)*1.0625),0,4080)/16)
            y=cells(ar['sharp'])
        u=np.rint(c.sum(2)).astype('i4');pp=np.pad(u,1,mode='edge')
        dx=pp[1:-1,2:]-pp[1:-1,:-2];dy=pp[2:,1:-1]-pp[:-2,1:-1];ax,ay=abs(dx),abs(dy)
        ori=np.where(ax+ay<84,0,np.where(2*ay<ax,1,np.where(2*ax<ay,2,np.where(dx*dy>=0,3,4))))
        bins=np.where(u<256,0,np.where(u<600,1,2))*5+ori
        rng=np.random.default_rng([432923,int(key),GROUPS.index(group),f]);n=1200
        yy=rng.integers(2,106,size=n);xx=rng.integers(2,190,size=n)
        y=y[yy,xx].astype('f8');b=bins[yy,xx]
        x=np.concatenate([c[yy+dy,xx+dx] for dy in range(-2,3) for dx in range(-2,3)]+[np.full((n,1),32)],axis=1).astype('f8')
        for k in np.unique(b):
            sel=b==k;v=x[sel];counts[k]+=np.sum(sel);normal[k]+=v.T@v;target[k]+=v.T@y[sel]
    assert counts.sum()==30*3*6*1200,(counts.sum(),30*3*6*1200)
    weights=[]
    for k in range(15):
        d=np.ones(101)*counts[k]*2.;d[-1]=max(1,counts[k])*.001
        weights.append(np.linalg.solve(normal[k]+np.diag(d),target[k]))
    np.save(D/'refit.npy',np.rint(np.stack(weights)*1024).astype('i2'))
    write(D/'refit-samples.json',counts.tolist())
def tables():
    rt=Runtime();stats={k:np.zeros((288,2),'f8') for k in ('old','refit')}
    for key,group,f,p in inputs('train'):
        with np.load(p) as ar:buf=pack(ar['raw']);target=ar['sharp']
        w=rt.output(buf,'wiener').astype('f4');code=rt.features(buf).ravel()
        for k in stats:
            d=rt.output(buf,k).astype('f4')-w
            for j,a in enumerate((cells((target-w)*d).sum(2),cells(d*d).sum(2))):
                stats[k][:,j]+=np.bincount(code,weights=a.ravel(),minlength=288)
    rt.close();out={}
    for k,vals in stats.items():
        nom,den=vals.sum(0);glob=np.clip(nom/den,0,1)
        for tag in ('local','color','full'):
            ix=localgroups(np.arange(288),tag)
            n=np.bincount(ix,weights=vals[:,0]);v=np.bincount(ix,weights=vals[:,1])
            alpha=np.clip((n+20000*glob)/(v+20000),0,1)
            out[k+'-'+tag]=np.rint(64*alpha[ix]).astype('u1').tolist()
        out[k+'-pooled']=float(glob)
    write(D/'tables.json',out)
if __name__=='__main__':
    while len(list((D/'data/train').glob('*/done.json')))<30:time.sleep(1)
    refit();tables()
