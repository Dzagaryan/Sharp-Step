import os,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
HERE=Path(__file__).resolve().parent;P=HERE.parent/'pointing-model';CP=HERE.parent/'closed-loop-pointing'
sys.path.insert(0,str(P))
from fit import fit_model
from model import prepare,inference,observe,features
from replay import Renderer
def read(p):return json.loads(p.read_text())
def save(p,q):p.write_text(json.dumps(q,indent=1,allow_nan=False)+'\n')
def donors():return sorted((CP/'runs').glob('point-*/hold/physics/trajectory.npz'))
def row(spec,root,arm,idx):
    f=root/'runs'/spec['clip_id']/arm;rows=read(f/'vision/pointing.json')['writes'];full=read(f/'metrics.json')
    with np.load(f/'physics/trajectory.npz') as z:
        ts=z['time_s'];g=z['imu'][0,:,:3];p=z['camera_position_m'][0];rot=Slerp(ts,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
    with np.load(f/'vision/frames.npz') as z:
        obs=[observe(v) for v in z['output']];cam=Renderer.from_pose(z['origin'][0],z['rotation'][0],spec['scene_seed'],True)
    src=donors();fake=src[(idx+13)%len(src)]
    with np.load(fake) as z:tf=z['time_s'];gf=z['imu'][0,:,:3]
    hist=[];rx=[];gx=[];sx=[];truth=[];anch=[];valid=[]
    for r in rows:
        t=r['apply_s'];tick=round(t*50);fid=r['frame']
        if not 2<=tick<=60:continue
        if fid is None:valid.append(False);continue
        if not hist or hist[-1][0]!=(fid+.5)/30:hist.append(((fid+.5)/30,obs[fid]))
        allow=ts<=r['latest_gyro_s']+1e-9;sh=tf<=r['latest_gyro_s']+1e-9
        a,av=features(hist[-5:],t,None,None,'visual');b,bv=features(hist[-5:],t,ts[allow],g[allow],'gyro')
        s,sv=features(hist[-5:],t,tf[sh],gf[sh],'gyro')
        cam.paint(np.array([np.interp(t,ts,v) for v in p.T]),rot(min(t,ts[-1])).as_matrix());target=np.nonzero(cam.ids==3)[1]
        if len(target)==0:valid.append(False);continue
        y=target.mean();valid.append(True);rx.append(a);gx.append(b);sx.append(s);truth.append(y);anch.append([av['visual'],bv['gyro_visual'],sv['gyro_visual']])
        errors=full['ticks'][tick-2];np.testing.assert_allclose(min(32.,abs(r['u']-y)/2),errors['px192'],rtol=0,atol=2e-6)
    assert len(valid)==59
    return dict(visual=np.asarray(rx),gyro=np.asarray(gx),sham=np.asarray(sx),truth=np.array(truth),anchors=np.array(anch),valid=np.array(valid))
def build(i,phase):
    os.sched_setaffinity(0,{(10,12,14)[i]});cv2.setNumThreads(1)
    root={'train':CP,'old':P,'optimized':P/'optimized'}[phase];specs=read(root/'design.json')['clips']
    if phase=='optimized':assert (root/'results.json').is_file() and all((root/'runs'/r['clip_id']/m/'metrics.json').is_file() for r in specs for m in ('learn_visual','learn_gyro','gyro_visual'))
    arm='hold' if phase=='train' else 'learn_visual';dest=HERE/('ablation-'+phase);dest.mkdir(exist_ok=True)
    for j in range(i,len(specs),3):
        s=specs[j];f=dest/(s['clip_id']+'.npz')
        if not f.exists():np.savez_compressed(f,**row(s,root,arm,j))
def lift(x,l):
    q=(x[:,:18]-l['mu'])/l['sd'];return np.column_stack([x,np.clip(q,-10,10)*np.roll(np.clip(q,-10,10),5,axis=1)])
MODES={'visual_lift':('lift',0),'gyro_lift':('lift',1),'visual_all':('gyro',0),'gyro_all':('gyro',1),'sham_all':('sham',2)}
def fit():
    files=sorted((HERE/'ablation-train').glob('*.npz'));assert len(files)==36
    xu={k:[] for k in ('visual','gyro','sham','truth','anchors')}
    for f in files:
        with np.load(f) as z:
            for k in xu:xu[k].append(z[k])
        with np.load(P/'development/hold'/f.name) as ref:
            for k in ('visual','gyro','truth'):np.testing.assert_allclose(xu[k][-1],ref[k],rtol=0,atol=3e-7)
    u={k:np.concatenate(v) for k,v in xu.items()};l=dict(mu=u['visual'][:,:18].mean(0).tolist(),sd=u['visual'][:,:18].std(0).clip(1e-3).tolist());u['lift']=lift(u['visual'],l)
    models={k:fit_model(u[col],u['truth']-u['anchors'][:,i],'mlp-32') for k,(col,i) in MODES.items()}
    save(HERE/'ablation-frozen.json',dict(lift=l,models=models))
def stats(x):
    x=np.asarray(x);v=x[np.random.default_rng(352763).integers(len(x),size=(20000,len(x)))].mean(axis=1)
    return dict(mean=float(x.mean()),ci=np.quantile(v,[.025,.975]).tolist(),wins=int((x>0).sum()))
def score(phase):
    freeze=read(HERE/'ablation-frozen.json');orig=read(P/'selection.json');models={k:prepare(v) for k,v in freeze['models'].items()};out={}
    root=P if phase=='old' else P/'optimized';cells={}
    for s in read(root/'design.json')['clips']:
        with np.load(HERE/('ablation-'+phase)/(s['clip_id']+'.npz')) as z:
            a=z['anchors'];y=z['truth'];valid=z['valid'];xx={k:z[k] for k in ('visual','gyro','sham')};xx['lift']=lift(xx['visual'],freeze['lift'])
            pred={k:a[:,j]+inference(xx[col],models[k]) for k,(col,j) in MODES.items()}
            pred.update(orig_visual=a[:,0]+inference(xx['visual'],prepare(orig['visual']['coefficients'])),orig_gyro=a[:,1]+inference(xx['gyro'],prepare(orig['gyro']['coefficients'])),physical=a[:,1],image=a[:,0])
            errors={}
            for k,v in pred.items():
                e=np.full(len(valid),32.);e[valid]=np.minimum(32.,abs(v-y)/2);errors[k]=[e.mean(),np.quantile(e,.95)]
            cells.setdefault(s['split'],[]).append(errors)
    for split,rows in cells.items():
        arr={k:np.array([v[k] for v in rows]) for k in rows[0]}
        pairs=[('orig_visual','orig_gyro'),('visual_lift','gyro_lift'),('visual_all','gyro_all'),('visual_lift','visual_all'),('gyro_lift','gyro_all'),('sham_all','gyro_all'),('orig_visual','visual_lift'),('orig_gyro','gyro_all')]
        out[split]=dict(absolute={k:v.mean(0).tolist() for k,v in arr.items()},gains={b+'_vs_'+a:[stats((arr[a]-arr[b])[:,j]) for j in (0,1)] for a,b in pairs})
    save(HERE/('ablation-'+phase+'.json'),out)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='fit':fit()
    elif cmd.startswith('data_'):
        phase=cmd.split('_')[1]
        with ProcessPoolExecutor(3) as p:list(p.map(build,range(3),[phase]*3))
    else:score(cmd)
