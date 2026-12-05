from experiment import *
def interval(v,b):
 v=np.array(v,float);b=np.array(b);ok=np.isfinite(v);v=v[ok];b=b[ok];u=np.unique(b)
 if not len(v):return None
 cnt=np.array([(b==z).sum() for z in u]);s=np.array([v[b==z].sum() for z in u]);q=np.random.default_rng(41362).integers(len(u),size=(40000,len(u)));m=s[q].sum(1)/cnt[q].sum(1)
 return dict(mean=float(v.mean()),ci95=np.quantile(m,[.025,.975]).tolist(),n=int(len(v)),n_blocks=len(u),wins=int(((s/cnt)>0).sum()),block_avg=(s/cnt).tolist(),blocks=u.tolist())
def main():
 z=dict(np.load(H/'point-forecasts.npz'));z.update(dict(np.load(H/'full-control.npz')))
 ok=z['verified'];central=z['central'];b=np.arange(len(ok))//50;res={};arms={k[5:]:v for k,v in z.items() if k.startswith('pred_')};active=z['active'];ages=z['age'];late=z['true_target_row_minus_decision_s']*1000
 for n,mask in [('central',central),('all',np.ones_like(central)),('central_actual',np.abs(late-50)<=5),('old_echo_test_central',central&(np.arange(len(ok))>=299)[:,None])]:
  valid=ok&mask;k0=valid.sum(1);has=k0>0;q={};ret={};pt98={}
  for k,x in arms.items():
   e=.4*np.linalg.norm(x-z['measured'],axis=2);v=(valid*e).sum(1)/k0.clip(1);v[~has]=np.nan
   q[k]=v;ret[k]=float(np.mean(((e<=1)&valid).sum(1)[has]/k0[has])*100)
  comp={m:interval(q[m]-q['routed'],b) for m in ['ordinary','current','stale','swap','zero','old_gyro_flow','old_gyro','visual_cv','late_full_gyro','full_sensor','full_routed']}
  full=interval(q['full_sensor']-q['full_routed'],b);new=interval(q['sensor']-q['current'],b)
  res[n]=dict(n_windows=int(has.sum()),verified=int(valid.sum()),assigned=int((z['has']&mask).sum()),active=int((has&active).sum()),inactive=int((has&~active).sum()),horizon_ms=np.quantile(late[valid],[0,.05,.5,.95,1]).tolist(),absolute={k:float(np.nanmean(v)) for k,v in q.items()},paired=comp,full_paired=full,always_paired=new,within_1_percent=ret)
 write(H/'results.json',dict(groups=res,assigned_windows=len(ok),all_sensors_valid=int(z['sensor_valid'].sum()),active=int(active.sum()),fresh_age_ms=np.quantile(ages*1000,[0,.1,.5,.9,1]).tolist(),masks=['central source-coordinate rows ±5 ms from centre','full field','actual target-row ±5 ms (only for evaluation)','old echo test i400...699']))
if __name__=='__main__':main()
