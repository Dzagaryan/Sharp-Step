from geometry_input import *
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.base import BaseEstimator, TransformerMixin
import pickle,hashlib,time
PARAM={'linear1':.01,'linear2':.10,'linear3':1.,'trees':None}
ALLARMS=['isolated_state','body','old','metadata','current','lagged','decoy']
class Clip(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None):return self
    def transform(self,X):return np.clip(X,-5,5)
def load(tag,m):
    with np.load(P/'inputs'/m/(tag+'.npz')) as file:d=dict(file)
    with np.load(P/'labels'/(tag+'.npz')) as file:
        d.update(xy=file['xy'],target=file['target'],mask=file['valid'],has=file['has'],fb=file['next_fb'],ncc=file['next_ncc'],past=file['past'])
    d['tag']=tag;return d
def make_target(d,arm):
    sensor=arm=='isolated_state'
    src=d['gyro'] if sensor else d['base'];basis=d['basis'][:,:,:6] if sensor else d['basis']
    return np.stack([coeff(b,t-x-g,v).reshape(-1) for b,t,x,g,v in zip(basis,d['target'],d['xy'],src,d['mask'])])
def cols(d,arm,replace=None):
    if arm=='isolated_state':return d['xstate']
    x=[d['xstate'],d['xvis']]
    if arm not in ('body',):x.append(d['old'])
    if arm in ('current','lagged','metadata','decoy'):
        name=replace or {'current':'cmd','lagged':'old','decoy':'shuf','metadata':'cmd'}[arm]
        extra=d[name].copy()
        if arm=='metadata':extra[:,:12]=0
        x.append(extra)
    if arm.startswith('echo'):
        x.append(d['act_state'])
        if arm=='echo_plus':x.append(d['joint_cmd'])
    return np.column_stack(x)
def fit(ds,arm,method):
    X=[];Y=[]
    for d in ds:
        k=d['valid']&(d['mask'].sum(1)>=8)
        if 'idmask' in d:k&=d['idmask']
        if arm in ('current','lagged','decoy','metadata'):k&=d['hascmd']
        X.append(cols(d,arm)[k]);Y.append(make_target(d,arm)[k])
    x=np.concatenate(X);y=np.concatenate(Y)
    if method=='trees':
        est=ExtraTreesRegressor(n_estimators=60,min_samples_leaf=12,max_features=.65,n_jobs=1,random_state=827310)
    else:est=make_pipeline(StandardScaler(),Clip(),Ridge(alpha=PARAM[method]*len(x),solver='cholesky'))
    return est.fit(x,y)
def est(d,arm,model,replace=None):
    sens=arm=='isolated_state';src=d['gyro'] if sens else d['base'];b=d['basis'][:,:,:6] if sens else d['basis']
    a=model.predict(cols(d,arm,replace)).reshape(len(src),b.shape[2],2)
    return d['xy']+src+np.einsum('tni,tij->tnj',b,a)
def errors(d,out):
    e=np.linalg.norm(out-d['target'],axis=-1);v=d['mask'];n=v.sum(1)
    return (np.minimum(20,e)*v).sum(1)/n.clip(1),e
def choose(ds):
    vals={}
    for m in PARAM:
        v=[]
        for i,d in enumerate(ds):
            model=fit([u for j,u in enumerate(ds) if i!=j],'old',m)
            f,_=errors(d,est(d,'old',model));k=d['valid']&d['mask'].any(1);v.append(np.mean(f[k]))
        vals[m]=np.mean(v)
    return min(vals,key=vals.get),vals
def train(mode):
    bind(list(PARAMS).index(mode))
    if mode=='pre75':return
    paths=[P/'inputs'/mode/(tag+'.npz') for tag in SPEC['train']]
    while not all(p.is_file() for p in paths):time.sleep(.4)
    ds=[load(t,mode) for t in SPEC['train']];method,cv=choose(ds)
    models={arm:fit(ds,arm,method) for arm in ALLARMS}
    directory=P/'models';directory.mkdir(exist_ok=True)
    (directory/(mode+'.pkl')).write_bytes(pickle.dumps(models,protocol=5))
    write(directory/(mode+'.json'),dict(chosen=method,state_validation_losses=cv,norms='train only',train=list(SPEC['train'])))
def freeze():
    with ProcessPoolExecutor(4) as q:list(q.map(train,PARAMS))
    paths=[p for p in sorted((P/'models').glob('*')) if p.suffix in ('.pkl','.json')]
    write(P/'FROZEN.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),split=SPEC['holdout'],model_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},note='No TEST prediction scores opened. Test visual labels/pre-exposure features materialized independently in background.'))
if __name__=='__main__':freeze()
