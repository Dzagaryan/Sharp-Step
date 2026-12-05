"""Recompute applied estimates and evaluate prior-command visual competitor on common logged trajectories."""
from concurrent.futures import ProcessPoolExecutor
import os,json,hashlib,sys
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
HERE=Path(__file__).resolve().parent;P=HERE.parent/'pointing-model';DEV=HERE.parent/'closed-loop-pointing'
sys.path.insert(0,str(P))
from model import prepare,inference,observe,features
from replay import Renderer
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=1)+'\n')
def cfg():return read(P/'selection.json')
def jacu(u):return 276.*(1+((u-191.5)/276.)**2)
def command_features(t,c,u,visual,prior_t,prior_yaw):
    # Strictly prior issues, never the action being predicted on this tick.
    a=np.asarray(prior_t);w=np.asarray(prior_yaw)
    if len(a):assert a[-1]<t-1e-8
    def old(q):
        idx=np.searchsorted(a,q+1e-9,'right')-1;return w[idx] if idx>=0 else 0.
    age=t-c
    if age<0:raise ValueError('Undelivered image')
    nodes=np.unique(np.r_[c,a[(a>c)&(a<t)],t]);effective=sum(old(i)*(j-i) for i,j in zip(nodes[:-1],nodes[1:]))
    newest=old(t);past=old(c-.035);pastlong=old(c-.1);j=jacu(u)
    return np.array([j*effective,j*age*(newest-past),j*age*(newest-pastlong),j*age*(newest-(visual-u)/max(j*age,1e-6))])
def fit(x,y):
    x=np.concatenate(x);y=np.concatenate(y);s=np.maximum(np.sqrt(np.mean(x*x,axis=0)),.001);x=x/s
    return dict(scale=s.tolist(),coef=np.linalg.solve(x.T@x+len(x)*.05*np.eye(x.shape[1]),x.T@y).tolist())
def learn():
    settings=cfg()['visual'];f=prepare(settings['coefficients']);folders=sorted((P/'development/hold').glob('*.npz'))
    X=[];y=[];raw_y=[]
    for fpath in folders:
        with np.load(fpath) as z:
            xx=z['visual'];t=z['ticks'];coords=z['last'];truth=z['truth'];i=z['ids'];vis=z['analytic'][:,0]
            base=vis+inference(xx,f)
        logs=read(DEV/'runs'/fpath.stem/'hold/vision/pointing.json')['writes']
        tt=np.array([r['apply_s'] for r in logs]);ww=np.array([r['yaw_applied'] for r in logs])
        feats=[]
        for a,c,u,v in zip(t,(i+.5)/30.,coords,vis):
            m=tt<a-1e-8;feats.append(command_features(a,c,u,v,tt[m],ww[m]))
        X.append(feats);y.append(truth-base);raw_y.append(truth-vis)
    params=dict(augmented=fit(X,y),basic=fit(X,raw_y),sources=[p.stem for p in folders])
    save(HERE/'pointing-weights.json',params)
def correction(coef,x):return float(x/coef['scale']@np.array(coef['coef']))
def onroute(root,spec,arm):
    stop=HERE/('pointing-rows' if root==P else 'optimized-rows')/spec['clip_id']
    stop.mkdir(parents=True,exist_ok=True);dest=stop/(arm+'.json')
    if dest.exists():return
    folder=root/'runs'/spec['clip_id']/arm;state=read(folder/'vision/pointing.json');main=read(folder/'metrics.json')
    case=cfg();vm=prepare(case['visual']['coefficients']);gm=prepare(case['gyro']['coefficients']);control=read(HERE/'pointing-weights.json')
    with np.load(folder/'physics/trajectory.npz') as z:
        ts,gs,pos,quat=[z[k] for k in ('time_s','imu','camera_position_m','camera_orientation_wxyz')];gs=gs[0,:,:3];pos=pos[0];quat=quat[0]
        issue=z['joint_target_issued_s'];applied=z['joint_target_applied_s'];joints=z['joint_target_issued_rad'][0]
    with np.load(folder/'vision/frames.npz') as z:
        rgb=z['output'];cam=Renderer.from_pose(z['origin'][0],z['rotation'][0],spec['scene_seed'],True)
    # Use exact registered renderer; world truth is materialized only in the evaluator.
    att=Slerp(ts,Rotation.from_quat(quat[:,[1,2,3,0]]));obs=[observe(v) for v in rgb]; histories=[];pt=[];py=[]
    rows=[];replay_max=0;writecount=0;applied_gaps=[];future_samples=0
    published=read(folder/'vision/controller.json');frame_time={r['frame_id']:r for r in published['rows']}
    tgs=[];aq=[]
    for r in state['writes']:
        t=r['apply_s'];k=round(t*50);i=r['frame'];j=np.argmin(abs(issue-t));ja=np.argmin(abs(applied-t))
        assert abs(issue[j]-t)<1e-7 and r['target_hash']==hashlib.sha256(joints[j].tobytes()).hexdigest()
        applied_gaps.append(float(abs(applied[ja]-t)));writecount+=1
        if 2<=k<=60:
            cam.paint(np.array([np.interp(t,ts,z) for z in pos.T]),att(min(t,ts[-1])).as_matrix());target=np.nonzero(cam.ids==3)[1]
            if i is None or not len(target):row={m:32. for m in ('logged','visual','gyro','image_active','visual_active','visual_linear','geo')}
            else:
                c=(i+.5)/30.;assert c<=t+1e-8 and frame_time[i]['output_s']<=t+1e-5 and abs(t-r['t'])<1e-6
                if not histories or histories[-1][0]!=c:histories.append((c,obs[i]))
                last=r['latest_gyro_s'];assert last<=t+1e-9
                eligible=ts<=last+1e-10;v,a=features(histories[-5:],t,None,None,'visual');g,b=features(histories[-5:],t,ts[eligible],gs[eligible],'gyro')
                va=a[case['visual']['anchor']]+float(inference(v,vm));ga=b[case['gyro']['anchor']]+float(inference(g,gm));vis=a['visual']
                cf=command_features(t,c,obs[i][0][0],vis,pt,py)
                preds=dict(logged=r['u'],visual=va,gyro=ga,image_active=vis+correction(control['basic'],cf),
                           visual_active=va+correction(control['augmented'],cf),visual_linear=vis,geo=b['gyro_visual'])
                own=preds[{'learn_visual':'visual','learn_gyro':'gyro','gyro_visual':'geo'}[arm]]
                replay_max=max(replay_max,float(abs(own-r['u'])))
                label=float(target.mean());row={m:min(32.,abs(px-label)*.5) for m,px in preds.items()};tgs.append((k,i,t-c))
            archived=next(s for s in main['ticks'] if s['tick']==k)['px192'];np.testing.assert_allclose(row['logged'],archived,rtol=0,atol=2e-6)
            rows.append(dict(tick=k,frame=i,**row))
        pt.append(t);py.append(r['yaw_applied'])
    assert len(rows)==59 and replay_max<.001
    save(dest,dict(rows=rows,write_count=writecount,max_issue_apply_gap_s=max(applied_gaps),replay_max=replay_max,status=state['status']))
def lane(ix,phase):
    root=P if phase=='old' else P/'optimized';os.sched_setaffinity(0,{(10,12,14)[ix]});cv2.setNumThreads(1)
    specs=read(root/'design.json')['clips'];arms=('learn_visual','learn_gyro','gyro_visual')
    # closure gate, never compute a partial aggregate.
    assert all((root/'runs'/s['clip_id']/m/'metrics.json').is_file() for s in specs for m in arms)
    for spec,m in [(s,m) for s in specs for m in arms][ix::3]:onroute(root,spec,m)
def stats(x):
    a=np.array(x);draw=np.random.default_rng(918715).integers(len(a),size=(20000,len(a)));return dict(mean=float(a.mean()),ci=np.quantile(a[draw].mean(axis=1),[.025,.975]).tolist(),pos=int((a>0).sum()))
def summarize(phase):
    root=P if phase=='old' else P/'optimized';path=HERE/('pointing-rows' if phase=='old' else 'optimized-rows');arms=('learn_visual','learn_gyro','gyro_visual')
    out={}
    for group in ('nominal','transfer'):
        specs=[v for v in read(root/'design.json')['clips'] if v['split']==group];rows={};maxdev=maxag=0.;count=0;miss={}
        for a in arms:
            inputs=[read(path/s['clip_id']/(a+'.json')) for s in specs];maxdev=max(maxdev,max(x['replay_max'] for x in inputs));maxag=max(maxag,max(x['max_issue_apply_gap_s'] for x in inputs));count+=sum(x['write_count'] for x in inputs)
            miss[a]=dict(first_none=sum(q['rows'][0]['frame'] is None for q in inputs),all_none=sum(r['frame'] is None for q in inputs for r in q['rows']))
            per={m:[[np.mean([r[m] for r in q['rows']]),np.quantile([r[m] for r in q['rows']],.95)] for q in inputs] for m in ('logged','visual','gyro','image_active','visual_active','visual_linear','geo')}
            rows[a]={m:np.mean(v,axis=0).tolist() for m,v in per.items()}
            rows[a]['same_path_visual_active_vs_gyro']=[stats(np.asarray(per['visual_active'])[:,j]-np.asarray(per['gyro'])[:,j]) for j in (0,1)]
            rows[a]['own_routes']=per['logged']
        live=np.array(rows['learn_visual']['own_routes'])-np.array(rows['learn_gyro']['own_routes'])
        out[group]=dict(recomputed_live=[stats(live[:,i]) for i in (0,1)],same_path=rows,missing=miss,native_writes=count,max_replay_error_px=maxdev,max_applied_time_gap_s=maxag,
            note='same-path alternatives are offline equal-observation counterfactuals, not independent reruns of their motor control')
    save(HERE/('pointing-'+phase+'.json'),out)
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='fit':learn()
    elif arg.startswith('score_'):
        phase=arg.split('_')[1]
        with ProcessPoolExecutor(3) as pool:list(pool.map(lane,range(3),[phase]*3))
        summarize(phase)
