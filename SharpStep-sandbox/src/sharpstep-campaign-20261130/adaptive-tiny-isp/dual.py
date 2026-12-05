from models import *
from selection import ps
from collections import defaultdict
import csv
num=72
codes=np.arange(num)
i_strength=codes%8;i_lum=codes//8%3;i_colour=codes//24%3
basis=np.concatenate([np.eye(8)[i_strength],np.eye(3)[i_lum],np.eye(3)[i_colour],np.eye(24)[i_strength+8*i_colour]],axis=1)
class Dual(Runtime):
    def __init__(self):
        super().__init__()
        self.tab={k:np.array(v,'u1') for k,v in read(D/'tables.json').items() if isinstance(v,list)}
        self.lib=ctypes.CDLL(str(D/'dual.so'));self.lib.selected.argtypes=[ptr,ptr,ptr,ctypes.c_double,ptr,ptr,ptr,ptr,ptr,ptr,ptr];self.lib.selected.restype=ctypes.c_int
        self.config=read(D/'switch.json') if (D/'switch.json').exists() else None
        if self.config:self.weights=np.array(self.config['weights'],'f8')
    def adaptive(self,buf):
        src=np.frombuffer(buf,'u1');out=np.empty((216,384,3),'u1')
        p=[self.ctx,src.ctypes.data,self.weights.ctypes.data,self.config['bias']]
        for k in ('old','refit'):
            o=self.ops[k];p.extend([o.w.ctypes.data,o.b.ctypes.data,self.tab[k+'-full'].ctypes.data])
        choice=self.lib.selected(*p,out.ctypes.data)
        return out,choice
def data_for(rt,buf,gt):
    v={k:rt.output(buf,k) for k in ('mhc','wiener','old','refit')};feat=rt.features(buf)
    for k in ('old','refit'):v[k+'-full']=rt.output(buf,'conditional',k,rt.tab[k+'-full'])
    return v,feat
def train_switch():
    rt=Dual();xb=[];yb=[]
    for key,gr,f,p in inputs('train'):
        with np.load(p) as ar:buf=pack(ar['raw']);gt=ar['sharp']
        v,feat=data_for(rt,buf,gt);hist=np.bincount((feat%num).ravel(),minlength=num)/feat.size
        xb.append(hist@basis);yb.append(ps(v['old-full'],gt)-ps(v['refit-full'],gt))
    rt.close();x=np.stack(xb);y=np.array(yb);mean=x.mean(0);sd=x.std(0).clip(.002);z=(x-mean)/sd
    w=np.linalg.solve(z.T@z+np.eye(z.shape[1])*.02*len(z),z.T@(y-y.mean()))
    weights=basis@(w/sd);bias=y.mean()-mean@(w/sd)
    write(D/'switch.json',dict(weights=weights.tolist(),bias=float(bias),samples=len(y),training_rmse_db=float(np.mean((z@w+y.mean()-y)**2)**.5)))
def fixed_models(v):
    wi=v['wiener'].astype('i4');o=v['old'].astype('i4');r=v['refit'].astype('i4')
    for i in range(9):
        for j in range(9-i):
            yield f'triple-{i}-{j}',((i*o+j*r+(8-i-j)*wi+4)//8).astype('u1')
    for i in range(17):
        yield f'inner-{i}',pixblend(v['old-full'],v['refit-full'],4*i)
def choose_fixed():
    rt=Dual();z=defaultdict(list)
    for key,g,f,p in inputs('val'):
        with np.load(p) as ar:buf=pack(ar['raw']);gt=ar['sharp']
        v,feat=data_for(rt,buf,gt)
        for k,img in fixed_models(v):z[k].append(ps(img,gt))
    rt.close();means={k:float(np.mean(d)) for k,d in z.items()}
    select=lambda pref:max((k for k in means if k.startswith(pref)),key=lambda k:means[k])
    write(D/'fixed-expanded.json',dict(triple=select('triple'),inner=select('inner'),macro=means))
def make_outputs(rt,buf,gt):
    v,feat=data_for(rt,buf,gt);tab=read(D/'fixed-expanded.json');sel=read(D/'selection.json')
    for name in set([tab['triple'],tab['inner'],sel['global_mix']]):
        if name.startswith('triple'):
            _,i,j=name.split('-');i,j=int(i),int(j)
            im=((i*v['old'].astype('i4')+j*v['refit'].astype('i4')+(8-i-j)*v['wiener'].astype('i4')+4)//8).astype('u1')
        elif name.startswith('inner'):im=pixblend(v['old-full'],v['refit-full'],int(name.split('-')[-1])*4)
        else:
            k,_,i=name.split('-');im=pixblend(v[k],v['wiener'],int(i)*4)
        v[name]=im
    img,ix=rt.adaptive(buf)
    hist=np.bincount((feat%72).ravel(),minlength=72)/feat.size;agree=int((hist@rt.weights+rt.config['bias'])<0)
    assert ix==agree;np.testing.assert_array_equal(img,v[['old-full','refit-full'][ix]])
    v['switch']=img
    return v,ix
def score(stage):
    rt=Dual();rows=[]
    for key,g,f,p in inputs(stage):
        with np.load(p) as ar:buf=pack(ar['raw']);gt=ar['sharp']
        v,choice=make_outputs(rt,buf,gt);r={k:ps(im,gt) for k,im in v.items()}
        rows.append(dict(key=key,group=g,f=f,old_selected=int(choice==0),**r))
    rt.close();assert len(rows)==(15 if stage=='bridge' else 24)*3*6
    with (D/(stage+'.csv')).open('w') as stream:wr=csv.DictWriter(stream,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    groups={m:{g:np.mean([z[m] for z in rows if z['group']==g]) for g in GROUPS} for m in r}
    macro={k:np.mean(list(v.values())) for k,v in groups.items()};select=lambda names:max(names,key=lambda m:macro[m])
    ref=read(D/'selection.json');fix=read(D/'fixed-expanded.json');old=ref['legacy'];choice='switch'
    bound=min(groups[choice][g]-max(groups['old'][g],groups['wiener'][g]) for g in GROUPS)
    gain=macro[choice]-macro[old];ct=macro[choice]-max(macro[ref['global_mix']],macro['refit'],macro['old'])
    passgate=bool(gain>=.2 and bound>=-.10 and ct>=.10)
    effects={};worlds=sorted({r['key'] for r in rows});draw=np.random.default_rng(864912).integers(len(worlds),size=(12000,len(worlds)))
    for refm in r:
        if refm=='switch':continue
        effects[refm]={}
        for gr in ['all',*GROUPS]:
            diff=np.array([np.mean([row['switch']-row[refm] for row in rows if row['key']==k and (gr=='all' or row['group']==gr)]) for k in worlds])
            ci=np.quantile(diff[draw].mean(1),[.025,.975]);effects[refm][gr]=dict(reduction=float(diff.mean()),lo=ci[0],hi=ci[1],wins=int(np.sum(diff>0)))
    write(D/(stage+'-results.json'),dict(pass_gate=passgate,legacy=old,macro_gain=gain,min_group_gain=bound,conditional_gain=ct,
        group=groups,macro=macro,effects=effects,chosen_old_by_group={g:np.mean([r['old_selected'] for r in rows if r['group']==g]) for g in GROUPS}))
if __name__=='__main__':
    import sys,time
    if sys.argv[1]=='train':train_switch();choose_fixed()
    else:score(sys.argv[1])
