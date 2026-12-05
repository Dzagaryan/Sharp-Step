"""Recompute paired scientific contrasts from archived endpoint/prediction records."""
from pathlib import Path
from collections import defaultdict, Counter
import csv, json, hashlib, itertools
import numpy as np
from scipy.stats import beta
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent
B=H.parent
TRIAL=B.parent/'go2-command-value-trial.52Nva0ZI'
sources=set();stats={};paired=[]
def read(p):
 p=Path(p);sources.add(p);return json.loads(p.read_text())
def csv_rows(p):
 sources.add(p)
 with p.open() as f:return list(csv.DictReader(f))
def cp(k,n):
 if not n:return None
 return [0. if k==0 else float(beta.ppf(.025,k,n-k+1)),1. if k==n else float(beta.ppf(.975,k+1,n-k))]
def record(name,d,unit,measure,role='registered',cut=None,scheme='iid',blocks=None):
 keys=list(d);x=np.array([d[k] for k in keys],float);assert np.isfinite(x).all()
 w=int(sum(x>1e-10));t=int(sum(abs(x)<=1e-10));los=[(x.sum()-v)/(len(x)-1) for v in x] if len(x)>1 else []
 a=dict(unit=unit,measure=measure,role=role,interval_model=scheme,n=len(x),wins=w,ties=t,losses=len(x)-w-t,win_fraction=w/len(x),cp95=cp(w,len(x)) if scheme!='within_one' else None,cp95_non_ties=cp(w,len(x)-t) if scheme!='within_one' else None,mean=x.mean(),q10_q50_q90=np.quantile(x,[.1,.5,.9]).tolist(),worst=[keys[int(x.argmin())],float(x.min())],best=[keys[int(x.argmax())],float(x.max())],delete_one_range=[min(los),max(los)] if los else None)
 if cut is not None:a.update(practical_cut=cut,clear_cut=int(np.sum(x>=cut)),clear_cut_cp95=cp(int(np.sum(x>=cut)),len(x)) if scheme!='within_one' else None)
 if blocks:
  ds={b:[d[k] for k in keys if blocks[k]==b] for b in sorted(set(blocks.values()))}
  a['group_sensitivity']={b:float(np.mean([d[k] for k in keys if blocks[k]!=b])) for b in ds}
  a['group_means']={b:float(np.mean(v)) for b,v in ds.items()}
 stats[name]=a
 for key,val in zip(keys,x):paired.append(dict(contrast=name,unit=unit,id=key,gain=float(val),metric=measure))
def original():
 a=read(TRIAL/'results/adaptive-wait.json')['modes'];out={}
 for m,o in a.items():
  g=defaultdict(list)
  for c in o['clips']:
   g[str(c['seed'])].extend(v for e,z in c['tracks'].items() if e!='steady' for w in z for v in w['capped_endpoint_error_px_at_192']['immediate'])
  out[m]={k:float(np.mean(v)) for k,v in g.items()}
 b,c=out['kinematic_sensor_residual'],out['kinematic_joint_residual'];d={k:b[k]-c[k] for k in b};record('original_same_wait',d,'simulation seed','px192',cut=.020)
 assert np.isclose(np.mean(list(d.values())),read(TRIAL/'results/frontier-corrected.json')['matched_wait']['immediate']['endpoint_px_at_192']['estimate'])
def twist():
 root=B/'twist-transfer';design=read(root/'design.json')['families'];path=root/'predictions.npz';sources.add(path);z=np.load(path)
 y=z['truth'][:,:,2];keys=[m['family'] for m in design];domains={m['family']:m['split'] for m in design}
 u,v=np.meshgrid(np.linspace(-75,75,9),np.linspace(-41,41,7));rays=np.c_[np.ones(63),-u.ravel()/138,-v.ravel()/138]
 def errors(p):
  p=np.broadcast_to(p[:,:,2],y.shape).copy()
  def img(v):
   r=Rotation.from_rotvec(v[...,3:].reshape(-1,3)).as_matrix().reshape(*v.shape[:-1],3,3);q=(rays-v[...,:3][:,:,None,:])@r;return -138*q[...,1:]/q[...,:1]
  return [np.linalg.norm(img(p)-img(y),axis=-1).mean(-1),1000*np.linalg.norm(p[...,:3]-y[...,:3],axis=-1),np.rad2deg((Rotation.from_rotvec(p[...,3:].reshape(-1,3)).inv()*Rotation.from_rotvec(y[...,3:].reshape(-1,3))).magnitude()).reshape(y.shape[:2])]
 e={k:errors(z[k]) for k in ['state','linear','conditioned','analytic','calibrated']};strongest={m:min(['state','analytic','calibrated'],key=lambda t:e[t][j][:,:8].mean()) for j,m in enumerate(['px','mm','deg'])}
 for j,(m,c,units) in enumerate([('px',.2,'px192'),('mm',.5,'mm'),('deg',.1,'degrees')]):
  base=e[strongest[m]][j];candidate=e['conditioned'][j]
  record('twist_ordinary_'+m,dict(zip(keys,(base-candidate)[:,:8].mean(1))),'fork family',units,cut=c,blocks=domains)
 for name,ks,b in [('mixed',[7],'state'),('veto',[8],'state'),('vs_linear',list(range(8)),'linear'),('forward',[1,2],'state'),('lateral',[3,4],'state'),('yaw',[5,6],'state')]:
  record('twist_'+name,dict(zip(keys,(e[b][0]-e['conditioned'][0])[:,ks].mean(1))),'fork family','px192',role='registered secondary',blocks=domains)
def physical_twist():
 root=B/'physical-twist-forecast';plan=read(root/'design.json')['grandtour'];names=plan['holdout'];data={n:read(root/'outcomes/grandtour'/(n+'.json'))['5/onspeed'] for n in names}
 for band,j,label in [('all',0,'translation'),('any',0,'transition'),('any',3,'ray')]:
  d={}
  for n,o in data.items():
   r=o['methods'];d[n]=r[o['causal_sensor']][band]['mean'][2][j]-r['current'][band]['mean'][2][j]
  record('physical_100_'+label,d,'ANYmal mission','mm' if not j else 'px192',blocks={n:n[:10] for n in names})
def camera():
 root=B/'camera-domain-training';rows=[read(p) for p in (root/'scores').glob('*/*.json')];tags=sorted({r['mission'] for r in rows});folds=read(root/'folds.json');fs={t:f for f,ts in folds.items() for t in ts}
 assert all(r['mission'] not in folds[r['training_fold']] for r in rows)
 for l in ['50','200','1000']:
  allm=rows[0]['results'][l];mult={m:{t:np.mean([r['results'][l][m]['quality']['rgb']['db'][0] for r in rows if r['mission']==t]) for t in tags} for m in allm}
  eligible=['prior','extra','photon','classic','bm','bm4','mixed','adaptive','raw'];best=max(eligible,key=lambda m:np.mean(list(mult[m].values())))
  for name,base in [('initial','prior'),('best',best)]:
   record('camera_'+l+'_'+name,{t:mult['trained'][t]-mult[base][t] for t in tags},'HDR mission','dB full',role='registered',cut=.2,scheme='cross_fit_descriptive',blocks=fs)
   stats['camera_'+l+'_'+name]['global_comparator']=base
  # Each source picks its own strongest competitor: a deliberately optimistic control, distinct from globally best and resampled best mean.
  record('camera_'+l+'_local_envelope',{t:mult['trained'][t]-max(mult[b][t] for b in eligible) for t in tags},'HDR mission','dB full',role='conditional upper comparator',scheme='cross_fit_descriptive')
def odometry():
 root=B/'odometry-restoration/local-residual/independent';data=defaultdict(lambda:defaultdict(list))
 for p in (root/'scores').glob('*/*.json'):
  if not p.stem.isdigit():continue
  q=read(p)['rows']
  for m,v in q.items():data[p.parent.name][m].append((v['local']['all']['db'],np.mean(v['e']) if v['e'] else np.nan))
 out=read(root/'results.json')['by_route'];assert len(out)==len(data)
 for m in ['g','s','zt_dis']:
  record('odom_sim_vs_'+m,{k:np.mean(np.array(d['select'])[:,0])-np.mean(np.array(d[m])[:,0]) for k,d in data.items()},'simulation route','dB full',role='registered' if m in ['g','s'] else 'additional strong control')
 record('odom_sim_track',{r['key']:r['rows']['g']['all_epe']-r['rows']['select']['all_epe'] for r in out},'simulation route','px192',role='functional secondary',cut=.020)
 root=B/'odometry-restoration/physical-transfer';plan=read(root/'design.json')
 for ride in ['short','long']:
  by=defaultdict(lambda:defaultdict(list))
  for w in plan[ride]:
   ix=f"{w['block']}-{w['window']}"
   for rep in [0,1]:
    r=read(root/'scores'/ride/(ix+'-central-'+str(rep)+'.json'))['methods']
    for m in ['select','g','s','select_zero']:by[str(w['block'])][m].append(r[m]['rgb']['all']['db'])
  for m in ['g','s','select_zero']:
   record('odom_'+ride+'_vs_'+m,{b:np.mean(v['select'])-np.mean(v[m]) for b,v in by.items()},'time block of one OctoSense ride','dB full',scheme='within_one')
def timely():
 root=B/'timely-point';ar=defaultdict(lambda:defaultdict(list))
 for p in (root/'test').glob('*/*.json'):
  q=read(p);k,_,l,ms,m,phase,bus,alg=q['case'];arm=(f'{l}-{ms}-{m}',phase,bus,alg)
  for r in q['rows']:
   t=r['first'];e=r['observation_error_request'];ok=t is not None and (t-r['request'])/1e6<=1000/30 and e is not None and e<=2;ar[arm][k].append(100.*ok)
 for h in ['200-4-photon','50-8-photon','50-8-video']:
  cand=ar[h,-2,'ring','recover_group']
  for nm,other in [('vs_original',ar[h,-2,'pipe','single']),('vs_same_bus',ar[h,-2,'ring','single'])]:
   record('timely_'+h+'_'+nm,{k:np.mean(v)-np.mean(other[k]) for k,v in cand.items()},'fast-confirm route','percentage points',role='registered' if nm=='vs_original' else 'matched-component audit',cut=5)
 c=ar['50-8-video',-2,'ring','recover_group'];b=ar['50-8-photon',-2,'ring','recover_group']
 record('timely_video_vs_photon',{k:np.mean(v)-np.mean(b[k]) for k,v in c.items()},'fast-confirm route','percentage points',role='same photons and tracker')
def fid():
 from collections import Counter
 root=B/'fiducial-reading';third=read(root/'third-results.json')['methods']
 for m in ['raw','photon']:
  c=third['prehead']['individual'];o=third[m]['individual'];record('fid_prehead_'+m,{n:100*(v[1]-o[n][1])/v[0] for n,v in c.items() if v[0]},'visible-positive native world','percentage points',cut=5 if m=='raw' else 3)
 table=read(root/'results.json')['methods'];c=table['compact/tight/1']['individual'];b=table['four/tight/1']['individual'];record('fid_cnn_first',{k:100*(v[1]-b[k][1])/v[0] for k,v in c.items() if v[0]},'visible-positive native world','percentage points',cut=5)
def mount():
 root=B/'target-mount'
 for label,path,base,can,fold in [('primary',root/'live-test-frames.csv','mean','correct',None),('repaired_open',root/'repair/opened/frames.csv','base','plan','dedicated'),('repair_fresh',root/'repair/confirm/frames.csv','base','plan','dedicated')]:
  rows=csv_rows(path);a=defaultdict(lambda:defaultdict(list))
  for r in rows:
   if float(r['depth'])==1 and int(r['frame'])>=0 and r['label'] in [base,can] and (fold is None or r['load']==fold):a[r['family']][r['label']].append(float(r['rms']))
  record('mount_'+label,{k:np.mean(v[base])-np.mean(v[can]) for k,v in a.items()},'visual-fork family','px192 RMS',role='reused test, now development' if label=='repaired_open' else 'registered primary',cut=.01)
 # Five rows issues of the same block cannot count as new families; the tags here denote field of view only.
 for area in ['full','target']:
  path=root/'repair/confirm/rgb-frames.csv';rows=csv_rows(path);a=defaultdict(lambda:defaultdict(list))
  for r in rows:
   if r['area']==area and r['load']=='dedicated' and r['label'] in ['base','plan']:
    a[r['family']][r['label']].append(float(r['expected']))
  record('mount_rgb_'+area,{k:np.nanmean(v['plan'])-np.nanmean(v['base']) for k,v in a.items()},'fresh mount family','expected PSNR dB',role='registered secondary',cut=.2 if area=='full' else None)
def lineage_checks():
 # Adjacent engineering controls, registered in their own experiments; supplementary to this retrospective plan.
 for q in read(B.parent/'north-star-post-vs-raw-confirm-v1/routes.json'):
  assert len(q['windows'])==5
 routes=read(B.parent/'north-star-post-vs-raw-confirm-v1/routes.json')
 for base,end,mask in [('raw','post','visible'),('raw','post','initial'),('warp_photon','post','visible')]:
  record('north_'+mask+'_'+base+'_'+end,{r['route']:np.mean([w[mask][base]['epe']-w[mask][end]['epe'] for w in r['windows'] if w[mask]['n']]) for r in routes},'simulation route','px192',role='historical registered and component sensitivity',cut=.020)
 for l,v in read(B/'exposure-choice/transfer-results.json').items():
  z=v['families']
  for name,policy,other in [('chosen','plan_otf','sensor_otf'),('oracle','oracle_branch_split','oracle_common_split')]:
   record('exposure_'+l+'_'+name,{k:q[policy]['full']-q[other]['full'] for k,q in z.items()},'reused geometric fork family','dB full',role='choice or evaluated oracle',cut=.2)
 z=read(B/'causal-peer-audit/fresh-audit.json')['families']
 for m in ['ridge','gyro_visual','three_ridge']:
  record('landmark_vs_'+m,{k:q[m][0]-q['learned'][0] for k,q in z.items()},'visual-fork family','px192',role='pre-execution sensitivity')
 root=B/'pointing-model/optimized';modes=['learn_gyro','learn_visual','gyro_visual'];design=read(root/'design.json')['clips']
 for split in ['nominal','transfer']:
  data={r['clip_id']:{m:read(root/'runs'/r['clip_id']/m/'metrics.json')['statistics'] for m in modes} for r in design if r['split']==split}
  for met,m in [('avg','learn_visual'),('pointing_avg','learn_visual'),('pointing_avg','gyro_visual')]:
   record('pointing_'+split+'_'+met+'_vs_'+m,{k:d[m][met]-d['learn_gyro'][met] for k,d in data.items()},'separate native route','px192',role='sensor ablation or actual body angle')
 root=B/'target-mount/tracked-vision';r=csv_rows(root/'confirm-routes.csv')
 for metric,sgn in [('rms',-1),('target',1),('full',1),('target_noisy',1),('full_noisy',1),('offset',-1)]:
  a=defaultdict(lambda:defaultdict(list))
  for q in r:
   if q['ideal']=='0':a[q['family']][q['label']].append(float(q[metric]))
  dd={k:sgn*(np.mean(v['plan'])-np.mean(v['base'])) for k,v in a.items()}
  record('mount_tracked_'+metric,dd,'same confirm mount family','px192' if metric in ('rms','offset') else ('noisy RGB PSNR dB' if metric.endswith('_noisy') else 'expected PSNR dB'),role='new observation, reused mount worlds',cut=.2 if metric in ('full','full_noisy') else .01 if metric=='rms' else None)
def rendered_rgb():
 root=B/'restoration-confirm';base=root/'development/confirmation';nets=B/'temporal-network/evaluation/confirmation/841135'
 # Capture the project-primary 50e- setting. Pick best global comparator independently for each declared endpoint.
 d=read(root/'methods.json')['selection']['50']['chosen']
 for name,met,sgn in [('rgb','db',1),('joint','epe',-1)]:
  can,tr=d[name].rsplit('-',1);bank={};candidate={}
  def mean_at(w,m,t):
   return np.mean([q[m]['rgb']['db'][0] if met=='db' else q[m]['tracks'][t]['all']['epe'] for q in w.values()])
  for p in sorted(base.glob('*/50.json')):
   r=read(p);k=r['id'];w=r['windows'];q=read(nets/k/'50.json')['windows'];candidate[k]=mean_at(q,can,tr)
   for c in next(iter(w.values())):
    for t in (['standard'] if met=='db' else ['standard','gaussian']):bank.setdefault((c,t),{})[k]=mean_at(w,c,t)
  best=max(bank,key=lambda k:sgn*np.mean(list(bank[k].values())))
  record('restored90_'+met,{k:sgn*(v-bank[best][k]) for k,v in candidate.items()},'native simulation route','dB full' if met=='db' else 'px192',cut=.2 if met=='db' else .020)
  stats['restored90_'+met]['global_comparator']='-'.join(best)
def main():
 for work in [original,twist,physical_twist,camera,odometry,timely,fid,mount,lineage_checks,rendered_rgb]:work()
 (H/'stats.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
 with (H/'paired.csv').open('w')as f:
  w=csv.DictWriter(f,fieldnames=paired[0]);w.writeheader();w.writerows(paired)
 (H/'analysed-inputs.txt').write_text(''.join(f'{p.relative_to(B.parent)}\n' for p in sorted(sources)))
if __name__=='__main__':main()
