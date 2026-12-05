from prediction import *
from score import late_track
from analyze import ci
E=P/'event';AUX={'pre35':(.035,.005),'pre65':(.065,.005),'event5':(0,.005),'event20':(0,.020)}
def prepare(tag):
    bind(ordered.index(tag));PARAMS.update(AUX)
    for m in AUX:features(tag,m)
def augment(d,m):
    tag=d['tag']
    with np.load(P/'sensors'/(tag+'.npz')) as file:z=dict(file)
    now=z['cam_t'][101:700];end=now+.100;u=np.column_stack((z['cmd_linear'][:,:2],z['cmd_angular'][:,2]));ct=z['cmd_t']
    if m.startswith('event'):
        guard=.005 if m=='event5' else .020;ev=np.searchsorted(ct,now+.0215,'right').clip(0,len(ct)-1)
        ok=(ct[ev]>now+.0215)&(ct[ev]+guard<=end-.0215-.005);cut=np.where(ok,ct[ev],end-.055)
        assert np.array_equal(d['coverage'],ok)
    else:
        lead,guard={**PARAMS,**AUX}[m];cut=end-lead-guard
    times=cut[:,None]+np.array([-.150,-.075,-.030,0])[None,:]
    j=np.searchsorted(ct,cut,'right')-1;kw=np.searchsorted(ct,times,'right')-1;oldidx=np.minimum(kw,(j-1)[:,None])
    v=oldidx>=0;jj=oldidx.clip(0,len(ct)-1);age=times-ct[jj];v&=(age<=.2);old=np.where(v[...,None],u[jj],0)
    vcur=d['hascmd'];cur=np.where(vcur[:,None],u[j.clip(0)],0);delta=cur-old[:,-1];s=d['shuf'][:,:12].reshape(len(j),4,3)[:,-1]
    numeric=lambda v:np.column_stack((v,v*abs(v),v*(end-cut)[:,None]/.05))
    history=np.column_stack((old.reshape(len(j),-1),v,age.clip(0,.22)*5,(cut-ct[j.clip(0)]).clip(0,.22)*5))
    d.update(history_early=history,innovation=numeric(delta),fake=numeric(s-old[:,-1]),payload_change=(abs(delta).max(1)>=.005)&v[:,-1]&vcur,lead=end-cut-guard)
    return d
def x(d,k):
    src=[d['xstate'],d['xvis'],d['lead']*20]
    if k!='body':src.append(d['history_early'])
    if k in ('current','wrong','zero'):
        src.append({'current':d['innovation'],'wrong':d['fake'],'zero':np.zeros_like(d['innovation'])}[k])
    return np.column_stack(src)
def fit_event(ds,k):
    xs=[];ys=[]
    for d in ds:
        valid=d['valid']&d['mask'].any(1);xs.append(x(d,k)[valid]);ys.append(make_target(d,'body')[valid])
    vx=np.concatenate(xs);vy=np.concatenate(ys)
    return make_pipeline(StandardScaler(),Clip(),Ridge(alpha=.1*len(vx),solver='cholesky')).fit(vx,vy)
def training():
    tags=list(SPEC['train'])
    with ProcessPoolExecutor(4) as q:list(q.map(prepare,tags))
    ds=[augment(load(t,m),m) for t in tags for m in ['pre25','pre35','pre50','pre65','event5']]
    bank={k:fit_event(ds,k) for k in ('body','prev','current','wrong')};p=E/'models.pkl';p.write_bytes(pickle.dumps(bank,protocol=5))
    write(E/'FROZEN.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),n_by_mode=[int(d['valid'].sum()) for d in ds]))
def lane_evt(tag):
    bind(ordered.index(tag));prepare(tag);model=pickle.loads((E/'models.pkl').read_bytes())
    for m in ('event5','event20'):
        d=augment(load(tag,m),m);p={};s={}
        for k in ['body','prev','current','wrong','zero','swap']:
            a=model['current' if k in ('swap','zero') else k].predict(x(d,'wrong' if k=='swap' else k)).reshape(599,8,2)
            v=d['xy']+d['base']+np.einsum('tni,tij->tnj',d['basis'],a);p[k]=v;s[k]=errors(d,v)[0]
        for k,v,ok in late_track(d,p,['current','prev']):
            err=np.minimum(20,np.linalg.norm(v-d['target'],axis=2));err[~ok]=20;s[k]=(err*d['mask']).sum(1)/d['mask'].sum(1).clip(1)
        valid=d['valid']&d['mask'].any(1);r={}
        for g,vg in [('all',valid),('changed_message',valid&d['payload_change']),('prior_250_change',valid&d['change'])]:
            r[g]=dict(N=int(vg.sum()),points=int(d['mask'][vg].sum()),lead_ms=quant(d['lead'][vg]*1000) if vg.any() else None,values={k:float(v[vg].mean()) if vg.any() else None for k,v in s.items()})
        write(E/m/(tag+'.json'),r)
def report():
    res={}
    for m in ('event5','event20'):
        ds=[parse(E/m/(t+'.json')) for t in SPEC['holdout']];res[m]={}
        for g in ds[0]:
            r=[d[g] for d in ds];ct={}
            for arm,ref in [('current',v) for v in ('body','prev','zero','wrong','swap')]+[('late_rgb_current','late_rgb_prev')]:
                values=[d['values'][ref]-d['values'][arm] if d['N'] else None for d in r]
                ct[arm+' vs '+ref]=dict(gain=ci(values),by_route=values)
            res[m][g]=dict(N=[v['N'] for v in r],points=[v['points'] for v in r],lead_ms=[v['lead_ms'] for v in r],contrasts=ct)
    write(E/'results.json',res)
if __name__=='__main__':
    training()
    with ProcessPoolExecutor(4) as q:list(q.map(lane_evt,SPEC['holdout']))
    report()
