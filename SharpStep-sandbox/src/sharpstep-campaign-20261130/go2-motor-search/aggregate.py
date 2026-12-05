from windows import *
from search import metrics
import importlib.util
def intervals(v,b):
    v=np.asarray(v,float);b=np.asarray(b);ok=np.isfinite(v);v=v[ok];b=b[ok];block=np.unique(b)
    if not len(v):return None
    c=np.array([(b==i).sum() for i in block]);s=np.array([v[b==i].sum() for i in block]);means=s/c
    rr=np.random.default_rng(41362).integers(len(c),size=(40000,len(c)));dist=s[rr].sum(1)/c[rr].sum(1)
    return dict(mean=float(v.mean()),ci95=np.quantile(dist,[.025,.975]).tolist(),n=int(len(v)),blocks=int(len(c)),blocks_won=int((means>0).sum()),block_means=means.tolist(),block_indices=block.astype(int).tolist())
def main():
    ws=[w for w in read(HERE/'design.json')['windows'] if w['split']=='test'];b=np.array([w['block'] for w in ws]);f=read(HERE/'FROZEN.json');r=f['radius'];cor=f['baseline'];th=f['threshold'];ter=f['leg_rms_tertiles']
    metrics_all=[];early=[];meta=[];raw_total={};near_masks=[];ww=[];gaps=[]
    for w in ws:
        with np.load(HERE/'records/test'/f"{w['j']}.npz") as z:
            i=z['ids'];y=z['observed'];age=float(z['age']);speed=float(z['speed']);n=len(z['uv'])
            m={};p={}
            for name in z.files:
                if name.startswith('xy_'):
                    key=name[3:];a=z[name];s=z['sc_'+key];t=.5 if key.endswith('_lk') else th
                    m[key]=metrics(a,s,t,i,y)
                    accepted=s>=t;good=(np.linalg.norm(a[i]-y,axis=1)<=2.5)&accepted[i];unk=np.ones(n,bool);unk[i]=False
                    raw_total.setdefault(key,np.zeros(5,int))[:]+=[sum(good),sum(accepted[i])-sum(good),len(y)-sum(accepted[i]),sum(accepted[unk]),sum(unk)]
                if name.startswith('init_'):
                    a=z[name];p[name[5:]]=float((.4*np.linalg.norm(a[i]-y,axis=1)).mean()) if len(i) else np.nan
            if len(i):
                g=abs(z['init_base_current'][i]-y);h=abs(z['init_base_sensor'][i]-y)
                gaps.append([np.mean(np.max(g,axis=1)<=r+.5),np.mean(np.max(h,axis=1)<=r+.5)])
            metrics_all.append(m);early.append(p);meta.append([n,len(i),int(z['ncycle']),int(z['poseok']),age,speed])
    meta=np.array(meta);m={k:np.stack([d[k] for d in metrics_all]) for k in metrics_all[0]};p={k:np.array([d[k] for d in early]) for k in early[0]}
    names=['correct','false','reject','all_issued','unknown_issued'];absolute={k:{q:intervals(v[:,i],b) for i,q in enumerate(names)} for k,v in m.items()}
    delta=lambda x,y:{q:intervals(m[x][:,i]-m[y][:,i],b) for i,q in enumerate(names)}
    pairs={}
    for comp in ['base_sensor_'+str(r),cor+'_'+str(r),'base_stale_'+str(r),cor+'_12','wide_lk','init_lk','motor_lk','oracle_'+str(r)]:
        now=f'base_current_{r}';pairs[f'{now} minus {comp}']=delta(now,comp)
    for k in ('wide_lk','init_lk','motor_lk',cor+'_12',f'oracle_{r}'):
        pairs[f'{k} minus {cor}_{r}']=delta(k,f'{cor}_{r}')
    robustness={}
    for k in ('base','guard5','guard10','guard20','motor10','motor20','no_legs','no_accel','no_legs_accel'):
        se=p[k+'_sensor'];cu=p[k+'_current'];robustness[k]={'sensor':intervals(se,b),'motor':intervals(cu,b),'improvement':intervals(se-cu,b)}
    ctx={}
    diff=p['base_sensor']-p['base_current'];action=m[f'base_current_{r}']-m[f'{cor}_{r}']
    for k,mask in [('updated_recently',meta[:,4]<=.020),('older_20_100',(meta[:,4]>.020)&(meta[:,4]<=.100)),('static_over100',meta[:,4]>.100),('low_leg_speed',meta[:,5]<ter[0]),('middle_leg_speed',(meta[:,5]>=ter[0])&(meta[:,5]<ter[1])),('higher_leg_speed',meta[:,5]>=ter[1])]:
        ctx[k]=dict(assigned=int(mask.sum()),epe=intervals(diff[mask],b[mask]),consumer_correct=intervals(action[mask,0],b[mask]),consumer_false=intervals(action[mask,1],b[mask]))
    arr=np.array(gaps).mean(0)
    info=dict(windows=len(ws),with_reference=int(np.sum(meta[:,1]>0)),probes=int(meta[:,0].sum()),verified=int(meta[:,1].sum()),completed_cycles=int(meta[:,2].sum()),r=r,baseline=cor,ncc_threshold=th,leg_rms_tertiles=ter,spatial_capture_percent=dict(motor=float(arr[0]*100),sensor=float(arr[1]*100)),absolute=absolute,difference=pairs,pooled_counts={k:v.tolist() for k,v in raw_total.items()},pooled_count_order=['correct','false','reject','unverified_accepted','unverified_total'],early_error_px192={k:intervals(v,b) for k,v in p.items()},robustness=robustness,regimes=ctx)
    write(HERE/'results.json',info)
    print({k:v for k,v in info.items() if k not in ('absolute','difference','robustness','regimes','early_error_px192','pooled_counts')})
    print(pairs[f'base_current_{r} minus {cor}_{r}']['correct'])
if __name__=='__main__':main()
