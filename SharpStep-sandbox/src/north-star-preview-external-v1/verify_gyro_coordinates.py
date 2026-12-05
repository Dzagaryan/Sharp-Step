"""Match exact integrated active gyro coordinates to the upstream author quaternion integrator."""
import time
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import evaluate as e
from brightness_legacy import historical

def field(r0,r1):
    relative=e.TO_CV@(r0.T@r1)@e.TO_CV.T
    identity=np.broadcast_to(np.eye(3)[:,:,None],(3,3,e.H))
    delta=np.broadcast_to(relative[:,:,None],(3,3,e.H))
    return np.stack(e.gyro_helpers().computeBlurfield(np.concatenate((identity,delta),axis=2),e.camera_matrix(e.H,e.W),e.H,e.H,e.W))

def fixture():
    # Constant angular speed in optical RDF. A nonvertical axis exercises Bx when By rounds to zero.
    rate=np.array([.22,-1.14,.06]);duration=.008;center=1.
    r0=Rotation.from_rotvec([.12,.29,-.25]).as_matrix()
    r1=r0@e.TO_CV.T@Rotation.from_rotvec(rate*duration).as_matrix()@e.TO_CV
    predicted=e.gs_field(np.array([0.,.8]),np.stack([rate,rate]),center,duration*1000)
    exact=field(r0,r1)
    assert np.array_equal(predicted,exact)
    return dict(rate_optical_rad_s=rate.tolist(),all_values_identical=True,sha256=e.sha(exact),nonzero=int(np.count_nonzero(exact!=128)))

def case_outputs(case,net):
    src=e.FORK/'cases'/case;v=src/'vision';rows={r['frame_id']:r for r in e.read(v/'photon-stages.json')['frames']}
    seed=e.read(v/'controller.json')['seed']
    with np.load(v/'photon-rgb.npz') as f:raw=f['noisy_rgb'][36:48]
    with np.load(src/'physics/trajectory.npz') as f:
        t=f['time_s'];pos=f['camera_position_m'][0];q=f['camera_orientation_wxyz'][0][:,[1,2,3,0]]
    centers=(np.arange(36,48)+.5)/30;rot=Slerp(t,Rotation.from_quat(q));rr=rot(centers).as_matrix()
    xyz=np.column_stack([np.interp(centers,t,axis) for axis in pos.T]);view=e.Renderer.from_pose(xyz[0],rr[0],seed)
    target=[];depth=[];outputs={key:[] for key in ['keras215','KerasPreprocessing105','radiometric']};audit=[]
    for j,c in enumerate(centers):
        row=rows[j+36];ms=row['exposure_ms'];im=raw[j];assert e.sha(im)==row['noisy_rgb_sha256']
        left,right=rot([c-ms/2000,c+ms/2000]).as_matrix()
        g=field(left,right)
        with e.torch.inference_mode():y=net(e.model_input(im,g))[0].permute(1,2,0).contiguous().numpy()
        modern,absolute=e.prep_readout(y);old,_=historical(y)
        for key,value in zip(outputs,[modern,old,absolute]):outputs[key].append(value)
        view.paint(xyz[j],rr[j]);target.append(e.to_uint8(view.linear));depth.append(view.depth.copy());audit.append(dict(frame=j+36,ms=ms,sha256=e.sha(g)))
    target=np.stack(target);d=e.replay.metrics(target,np.stack(depth),xyz,rr,{k:np.stack(v) for k,v in outputs.items()})
    for k,stack in outputs.items():
        diff=np.array(stack,dtype='f4')-target
        d['scores'][k]['full_psnr']=float(np.mean(10*np.log10(255**2/(diff**2).mean((1,2,3),dtype='f8'))))
        d['scores'][k]['mean_signed_levels']=float(diff.mean(dtype='f8'))
    return dict(case=case,scores=d['scores'],fields=audit)

if __name__=='__main__':
    check=fixture()
    path=e.PUB/e.CHECKS['gyro'];assert e.sha_file(path)==e.read(e.ROOT/'results.json')['official_weights'][path.name]
    net=e.DeepGyro(path).to('cpu',memory_format=e.torch.channels_last).eval()
    data=[]
    for s in e.SEEDS:
        for b in e.BRANCHES:
            row=case_outputs(s+'-'+b,net);data.append(row);print(row['case'],flush=True)
    methods={k:{m:float(np.mean([r['scores'][k][m] for r in data])) for m in data[0]['scores'][k]} for k in data[0]['scores']}
    e.save(e.ROOT/'gyro-coordinate-audit.json',dict(fixture=check,causal_unchanged=True,active_ideal_gyro_methods=methods,cases=data))
