"""Paired by physical mission. GrandTour intervals use 14 independent mission identifiers."""
from signals import H,DES,read,write
from forecast import NAMES,BANDS
import numpy as np
Q=('mm','deg','px06','px1','px3','px8')
def main():
 allout={};case={}
 for ds in ('grandtour','jeplo'):
  names=DES[ds]['holdout'];data=[read(H/'outcomes'/ds/(n+'.json')) for n in names]
  for k in data[0]:
   out={};details={}
   for group in BANDS:
    ns=[d[k]['methods']['current'][group]['n'] for d in data];ids=np.flatnonzero(ns);nn=len(ids)
    if not nn:out[group]=dict(n=0,missions=0,counts=ns);continue
    metric={m:np.array([data[i][k]['methods'][m][group]['mean'] for i in ids]) for m in NAMES}
    best=np.array([data[i][k]['methods'][data[i][k]['causal_sensor']][group]['mean'] for i in ids]);contrast={}
    weights=np.random.default_rng(349171).multinomial(nn,[1/nn]*nn,20000)/nn if ds=='grandtour' and nn>=4 else None
    for m in NAMES:
     gain=best-metric[m];p=gain.mean(0);item=dict(sensor_minus_method=p.tolist(),mission_positive=(gain>0).sum(0).tolist(),per_mission_100ms=gain[:,2].tolist())
     if weights is not None:item['ci']=np.quantile((weights@gain.reshape(nn,-1)).reshape(-1,4,6),[.025,.975],axis=0).tolist()
     contrast[m]=item
    comparison={}
    for m in ('physics','sensor','simple','stale','shuf','swap_stale','swap_shuf'):
      delta=metric[m]-metric['current'];comp=dict(control_minus_current=delta.mean(0).tolist(),mission_positive=(delta>0).sum(0).tolist())
      if weights is not None:comp['ci']=np.quantile((weights@delta.reshape(nn,-1)).reshape(-1,4,6),[.025,.975],axis=0).tolist()
      comparison[m]=comp
    out[group]=dict(n=sum(ns),missions=nn,counts=ns,ids=[names[i] for i in ids],absolute={m:a.mean(0).tolist() for m,a in metric.items()},pooled={m:np.average(a,axis=0,weights=np.asarray(ns)[ids]).tolist() for m,a in metric.items()},gains=contrast,comp=comparison)
   for i,n in enumerate(names):
    d=data[i][k];details[n]=dict(n=d['counts'],max_obs_age_ms=d['max_input_age_ms'],mean_movement_mm=d['mean_true_movement_mm'],mean_movement_deg=d['mean_true_movement_deg'],counts={g:d['methods']['current'][g]['n'] for g in BANDS},
     primary_100ms={m:d['methods'][m]['all']['mean'][2] for m in NAMES},command_input=read(H/'derived'/n/'source.json')['command_extents'],command_events_gt_001=read(H/'derived'/n/'source.json')['command_events'])
   allout[ds+'/'+k]=out;case[ds+'/'+k]=details
 write(H/'results.json',dict(metrics=Q,h_ms=DES['h_ms'],strata=allout));write(H/'mission-summary.json',case)
if __name__=='__main__':main()
