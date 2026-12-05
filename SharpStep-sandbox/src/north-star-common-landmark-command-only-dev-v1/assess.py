"""Execute frozen command-only heads and the common optical operator."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,os,json,time,argparse
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from command_head import estimate,LAGS
D=Path(__file__).resolve().parent;R=D.parent
N=R/'north-star-fast-turn-preview-map-transfer-dev-v1';B=R/'north-star-common-landmark-optics-dev-v1';C=R/'north-star-common-landmark-preview-map-dev-v1'
sys.path.insert(0,str(N))
from measure import read,write,sha,relative,compare_geometry,P,W,filter_rgb_exact
from operator_map import subposes,prepare,apply
sys.path.insert(0,str(C))
from score import score,cvgray,follow_tracks
sys.path.insert(0,str(R/'north-star-command-live-dev-v1'))
from heads import IssuedHead
from input_features import weights

def establish(sharp,depth,ids,positions,quats,known):
    mask=np.zeros(depth[0].shape,'u1');mask[9:-9,9:-9]=255;mask[depth[0]>1]=0
    uv=cv2.goodFeaturesToTrack(cvgray([sharp[0]])[0],96,.02,6,mask=mask)[:,0]
    x,y=uv.round().astype(int).T
    z=depth[0,y,x];surface=ids[0,y,x];principal=np.array([191.5,107.5]);rot=Rotation.from_quat(quats[:,[1,2,3,0]]).as_matrix()
    xyz=positions[0]+(np.column_stack((np.ones(len(z)),(principal-uv)/276))*z[:,None])@rot[0].T
    local=np.einsum('tnd,tdk->tnk',xyz[None]-positions[:,None],rot);dep=local[:,:,0]
    tr=principal-276*local[:,:,1:]/np.maximum(.1,dep[...,None]);x,y=tr.round().astype(int).transpose(2,0,1);ix=(np.arange(12)[:,None],y.clip(0,215),x.clip(0,383))
    v=((x>=8)&(x<376)&(y>=8)&(y<208)&(dep>.1)&(abs(depth[ix]-dep)<=.035+.03*dep)&(ids[ix]==surface)).all(axis=0)
    use=np.zeros(len(z),bool)
    for p in known:
        k=p['id'];np.testing.assert_allclose(xyz[k],p['xyz_m'],rtol=0,atol=1e-12);assert v[k] and surface[k]==p['surface_id'];use[k]=True
    tr=tr[:,v].astype('f4');assert follow_tracks(cvgray(sharp),tr,2.)[0][-1,use[v]].all()
    return tr,use[v],surface[v]

def verify_heads(ch,c,l,nodes,tag,packet,preview):
    a='A' if tag in ('A','AP') else 'B';h=IssuedHead(a,weights(a,False));assert not hasattr(h,'telemetry')
    for k,cols in ch.items():
        measured,arr,vals=cols
        assert np.array_equal(arr,measured)
        for ts,v in zip(measured,vals):h.channels[k].add(ts,v)
    without=h.predict(c,l)
    if tag in ('AP','BP'):
        from preview_api import feature
        p=packet['packet'];g={'starts_s':p['apply_sim_s'],'initial_yaw':float(ch['cmd'][2][-1,2]),'yaw_rad_s':p['yaw_rad_s'],'ramp_s':0.,'end_s':p['end_sim_s'],'return_yaw':float(ch['cmd'][2][-1,2]),'arrived_s':packet['sim_s']}
        cs=ch['cmd'];diff=feature(c,l,cs[1],cs[2][:,2],g)-feature(c,l,cs[1],cs[2][:,2],None)
        ref=without+((diff/preview['scale'])@preview['weights']).reshape(5,6)
    else:ref=without
    np.testing.assert_allclose(ref,nodes,atol=1e-12,rtol=0)

def work(job):
    spec,bank,out,clocks,cpu,checks=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    case=spec['clip_id'];family=spec['family'];root=P/'physical'/case;old=read(C/'scores'/(case+'.json'));natural=read(N/'scores'/(case+'.json'))
    refs=read(B/'results.json')['families'][family]['points'];load=lambda k:np.load(bank/case/(k+'.npy'),mmap_mode='r')
    sharp,depth,ids=[load(k) for k in ('sharp','depth','id')]
    with np.load(root/'shutter-poses.npz') as z:poses=dict(z)
    tr,use,tags=establish(sharp,depth,ids,poses['center_position'][48:60],poses['center_orientation'][48:60],refs)
    wire=next(k for k in read(root/'wire.json')['events'] if k['kind']=='observer');assert json.loads(bytes.fromhex(wire['hex']))==wire['packet']
    with np.load(root/'native-events.npz') as a:
        mt=a['motor_s'];body=a['body_request'];q=a['joint_applied'];issued=a['motor_issued_host_s'];applied=a['motor_applied_host_s'];phys=a['sim_s'];host=a['observed_host_s']
    with np.load(root/'physics/trajectory.npz') as z:
        # Isolate audit of actuator commands from all measured telemetry; read only six keys, no q/dq.
        for name in ['body_command_available_s','body_command_issued_s','joint_target_available_s','joint_target_issued_s']:
            np.testing.assert_allclose(z[name][1:],mt,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(z['joint_target_issued_rad'][0,1:],q)
        np.testing.assert_allclose(z['body_command_m_s_rad_s'][0,1:],body,atol=1e-7,rtol=0)
    fr=read(root/'frames.json')['frames']
    modes=['B','BP','A','AP'];img={m+str(ms):[] for ms in (8,20) for m in modes};tim=[];history=[];gp=[]
    raws={m:load('raw'+str(m)) for m in (8,20)};clean={m:load('photon'+str(m)) for m in (8,20)}
    with np.load(W) as z:preview=dict(z)
    for j,f in enumerate(range(48,60)):
        p=fr[f];c=p['center_s'];l=p['lock_s'];at=np.argmin(abs(phys-l));assert abs(phys[at]-l)<1e-8
        assert wire['host_s']<=host[at] and wire['sim_s']<=l
        keep=mt<l-1e-10;assert np.all(issued[keep]<=host[at]) and np.all(applied[keep]<=host[at])
        h=dict(frame=f,cutoff=l,host_at_sample=float(host[at]),packet_host=wire['host_s'],packet_received=wire['sim_s'],latest_motor=float(mt[keep][-1]),latest_body_host=float(issued[keep][-1]),latest_target_host=float(applied[keep][-1]),body_value=body[keep][-1].tolist(),joint_sha=sha(q[keep][-1]),equal_tick_excluded=bool((abs(mt-l)<1e-10).any()),pred={})
        short={'cmd':(mt[keep],mt[keep],body[keep].astype('f4'))};both={**short,'target':(mt[keep],mt[keep],q[keep].astype('f4'))};history.append(h)
        for ms in (8,20):
            off=poses['times_ms'+str(ms)][f]-c;gt=relative(poses,ms,f)
            assert sha(gt)==natural['frames'][j]['exposure'][str(ms)]['outputs']['truth']['pose']
            assert sha(raws[ms][j])==old['input_sha'][j][3+(ms==20)]
            for tag in modes[j%4:]+modes[:j%4]:
                inlet=short if tag in ('B','BP') else both
                begin=time.perf_counter_ns();nodes=estimate(inlet,c,l,tag,wire,preview);mid=time.perf_counter_ns()
                path=subposes(nodes,off);maps=prepare(path);ready=time.perf_counter_ns()
                den=filter_rgb_exact(raws[ms][j],1000,ms);filtered=apply(den,maps);end=time.perf_counter_ns()
                np.testing.assert_array_equal(den,clean[ms][j])
                if checks:verify_heads(inlet,c,l,nodes,tag,wire,preview)
                w=compare_geometry(path,gt)['w2_mse'];key=tag+str(ms);h['pred'][key]={'pose':sha(path),'node':sha(nodes),'rgb':sha(filtered),'w2_mse':w}
                img[key].append(filtered);tim.append(dict(frame=f,mode=key,forecast_ms=(mid-begin)*1e-6,pre_ms=(ready-begin)*1e-6,post_ms=(end-ready)*1e-6,open_ms=1000*(c-l)-ms/2,close_ms=1000*(c-l)+ms/2))
    res={p:{k:score(seq,sharp,tr,use,tags,n) for k,seq in img.items()} for p,n in [('full',12),('early',2)]}
    write(out/(case+'.json'),dict(clip=case,family=family,branch=spec['branch'],metrics=res,history=history));write(clocks/(case+'.json'),tim);return case
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('bank',type=Path);ap.add_argument('output',type=Path);ap.add_argument('timing',type=Path);ap.add_argument('--cpus',default='23,25');ap.add_argument('--independent',action='store_true');x=ap.parse_args()
    for d in (x.output,x.timing):d.mkdir(parents=True,exist_ok=True)
    cpus=[int(v) for v in x.cpus.split(',')];specs=read(P/'design.json')['clips']
    with ProcessPoolExecutor(len(cpus)) as pool:
        for v in pool.map(work,[(s,x.bank,x.output,x.timing,cpus[i%len(cpus)],x.independent) for i,s in enumerate(specs)]):print(v,flush=True)
