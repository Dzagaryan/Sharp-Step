"""Zero-shot evaluation of both author HDF5 models on registered native shutter frames."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import torch

ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent;PROJECT=RUNS.parent;FORK=RUNS/'north-star-preview-forks-v1'
PUB=RUNS/'go2-published-baselines.uqFOEQkd';PHASE=RUNS/'north-star-preview-phase-v1'
sys.path[:0]=[str(PUB),str(PHASE),str(PROJECT),str(PROJECT/'control_gs'),str(PROJECT/'restoration')]
import replay
from published import DeepGyro,gyro_maps,gyro_helpers,camera_matrix
from render import H,W,FX,Renderer,to_uint8
import render
import scene_v2
from gather_launcher import load
cv2.setNumThreads(1);torch.set_num_threads(4);torch.set_num_interop_threads(1)
scene_v2.install_renderer();kernel=load();render.load_kernel=lambda:kernel
CHECKS={'blind':'DeepBlind.hdf5','gyro':'DeepGyro.hdf5'}
SEEDS=['fork-01','fork-02','fork-03'];BRANCHES=['positive','negative','hold']
NAMES=['raw','S',*[m+'_'+b for m in ('blind','gyro','gtgyro') for b in ('author','radiometric')]]
TO_CV=np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])
def read(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def sha_file(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def build():
    weights={};models={}
    trusted=read(PUB/'comparisons.json')['provenance']['weights_sha256']
    for k,file in CHECKS.items():
        h=sha_file(PUB/file);assert h==trusted[file],file
        weights[file]=h;models[k]=DeepGyro(PUB/file).to('cpu',memory_format=torch.channels_last).eval()
        warm=torch.full((1,3 if k=='blind' else 5,H,W),.5).contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():models[k](warm)
    return models,weights


def prep_readout(raw):
    minval=raw.min();shifted=raw-minval
    rng=shifted.max()
    rendered=np.clip(255*(shifted/rng),0.,255.).astype('u1') if rng else np.zeros(raw.shape,'u1')
    absolute=np.rint(255*np.clip(raw,0,1)).astype('u1')
    return rendered,absolute


def model_input(rgb,field=None):
    x=torch.from_numpy(np.array(rgb,copy=True)).permute(2,0,1).float()
    if field is not None:x=torch.cat((x,torch.from_numpy(np.ascontiguousarray(field)).float()),dim=0)
    return x[None].div_(255).contiguous(memory_format=torch.channels_last)


def gs_field(t,gyro,time_c,ms):
    # Original public GS implementation uses a constant rotation for all scan lines; angles follow optical RDF.
    args=dict(reference_s=[time_c],raw_ready=[time_c+ms/2000],real_measured=t,real_delivered=t+.020,real_imu=gyro)
    return gyro_maps(args,'real','raw',(ms/1000,0),(H,W))[0]


def ideal_field(capture,c,ms):
    op,cl=capture([c-ms/2000,c+ms/2000]).as_matrix()
    relative=TO_CV@(cl.T@op)@TO_CV.T
    r=np.concatenate((np.repeat(np.eye(3)[:,:,None],H,axis=2),np.repeat(relative[:,:,None],H,axis=2)),axis=2)
    return np.stack(gyro_helpers().computeBlurfield(r,camera_matrix(H,W),H,H,W))


def map_stats(field):
    length=np.linalg.norm(field.astype('f4')-128,axis=0)
    return dict(mean_px=float(length.mean()),p95_px=float(np.percentile(length,95)),nonzero_pixels=int(np.count_nonzero(length)),sha256=sha(field))


def case_score(name,models,case_index):
    case=FORK/'cases'/name;vision=case/'vision'
    controller=read(vision/'controller.json');stages=read(vision/'photon-stages.json')
    assert stages['restoration']=='photon_s' and stages['light']==1000
    records={r['frame_id']:r for r in stages['frames']}
    with np.load(vision/'photon-rgb.npz') as f: raw=f['noisy_rgb'][36:48];enhanced=f['enhanced_rgb'][36:48]
    with np.load(case/'physics/trajectory.npz') as f:
        t=f['time_s'];pos=f['camera_position_m'][0];quat=f['camera_orientation_wxyz'][0][:,[1,2,3,0]];gyro_flu=f['imu'][0,:,:3];imu6=f['imu'][0]
    rotations=Slerp(t,Rotation.from_quat(quat))
    ledger=[v for v in read(case/'sensor-packet-ledger.json')['rows'] if v['kind']=='imu']
    tm=np.array([r['measured_sim_s'] for r in ledger]);ta=np.array([r['available_sim_s'] for r in ledger]);ix=np.searchsorted(t,tm-1e-9)
    np.testing.assert_allclose(t[ix],tm,atol=1e-8,rtol=0);np.testing.assert_allclose(ta,tm+.020,atol=1e-8,rtol=0)
    for j,ind in enumerate(ix):assert sha(imu6[ind].astype('f4'))==ledger[j]['values_sha256']
    gyro=gyro_flu[ix]@TO_CV.T
    centers=(np.arange(36,48)+.5)/30;positions=np.column_stack([np.interp(centers,t,x) for x in pos.T]);rr=rotations(centers).as_matrix()
    view=Renderer.from_pose(positions[0],rr[0],controller['seed']);sharp=[];depth=[];metrics=[]
    out={n:[] for n in NAMES}
    for j,(t0,p,r) in enumerate(zip(centers,positions,rr)):
        k=36+j;source=records[k];ms=source['exposure_ms']
        assert ms in (2,8) and sha(raw[j])==source['noisy_rgb_sha256'] and sha(enhanced[j])==source['enhanced_rgb_sha256']
        view.paint(p,r);sharp.append(to_uint8(view.linear));depth.append(view.depth.copy())
        row=dict(frame_id=k,exposure_ms=ms,causal_cutoff_sim_s=t0+ms/2000,noisy_sha256=sha(raw[j]),calibrated_S_sha256=sha(enhanced[j]))
        last=np.flatnonzero(ta<=row['causal_cutoff_sim_s']+1e-9)[-1]
        row.update(last_gyro_measured_s=float(tm[last]),last_gyro_available_s=float(ta[last]),causal_packets=int(last+1))
        start=time.perf_counter_ns();causal=gs_field(tm,gyro,t0,ms);row['causal_map_ms']=(time.perf_counter_ns()-start)*1e-6
        start=time.perf_counter_ns();gt=ideal_field(rotations,t0,ms);row['oracle_map_ms']=(time.perf_counter_ns()-start)*1e-6
        row['causal_map']=map_stats(causal);row['gtgyro_map']=map_stats(gt)
        out['raw'].append(raw[j]);out['S'].append(enhanced[j])
        opts={'blind':None,'gyro':causal,'gtgyro':gt};cycle=['blind','gyro','gtgyro'];switch=(case_index*12+j)%3;cycle=cycle[switch:]+cycle[:switch]
        for key in cycle:
            inp=model_input(raw[j],opts[key]);net=models['blind' if key=='blind' else 'gyro']
            start=time.perf_counter_ns()
            with torch.inference_mode():result=net(inp)
            row[key+'_forward_ms']=(time.perf_counter_ns()-start)*1e-6
            prediction=result[0].permute(1,2,0).contiguous().numpy()
            if prediction.shape!=raw[j].shape or not np.isfinite(prediction).all():raise ValueError('Invalid published inference output')
            row[key+'_network_range']=[float(prediction.min()),float(prediction.max())]
            author,absraw=prep_readout(prediction);out[key+'_author'].append(author);out[key+'_radiometric'].append(absraw)
            if case_index==0 and j==0 and key in ('blind','gyro'):
                folder=ROOT/'parity';folder.mkdir(exist_ok=True)
                np.savez_compressed(folder/(key+'.npz'),input=inp.permute(0,2,3,1).contiguous().numpy(),torch_hwc=prediction,author_rgb=author)
        metrics.append(row)
    rgb={n:np.stack(o) for n,o in out.items()};target=np.stack(sharp)
    result=replay.metrics(target,np.stack(depth),positions,rr,rgb)
    for k,img in rgb.items():
        diff=img.astype('f4')-target
        mse=(diff**2).mean((1,2,3),dtype=np.float64);psnr=10*np.log10(255**2/mse)
        cmse=(diff[:,8:-8,8:-8]**2).mean((1,2,3),dtype=np.float64);crop=10*np.log10(255**2/cmse)
        assert abs(crop.mean()-result['scores'][k]['psnr'])<1e-6
        result['scores'][k].update(full_psnr=float(psnr.mean()),mean_signed_levels=float(diff.mean(dtype=np.float64)),full_psnr_each=psnr.tolist(),crop_psnr_each=crop.tolist())
    return dict(case=name,frames=metrics,tracking_support={k:result[k] for k in ('eligible','detected','visible')},scores=result['scores'],
                proof_input_artifacts={k:sha_file(case/k) for k in ('vision/photon-rgb.npz','vision/photon-stages.json','physics/trajectory.npz','sensor-packet-ledger.json')})


def aggregate(rows,weights):
    frames=[f for r in rows for f in r['frames']]
    qm={}
    for k in NAMES:
        rs=[r['scores'][k] for r in rows]
        qm[k]={z:float(np.mean([v[z] for v in rs])) for z in ('epe','retention','psnr','full_psnr','mean_signed_levels')}
        for ms in (2,8):
            vals=[r['scores'][k]['full_psnr_each'][j] for r in rows for j,e in enumerate(r['frames']) if e['exposure_ms']==ms]
            qm[k][f'gs{ms}_full_psnr_db']=float(np.mean(vals))
    base=qm['S']
    for v in qm.values():
        v['relative_to_recorded_S']=dict(epe_gain_px=base['epe']-v['epe'],retention_delta_frac=v['retention']-base['retention'],crop_db=v['psnr']-base['psnr'],full_db=v['full_psnr']-base['full_psnr'])
        v['meets_quality']=bool(base['epe']-v['epe']>=.020 and v['retention']>=base['retention']-.03 and v['psnr']>=base['psnr']-.10 and v['full_psnr']>=base['full_psnr']-.10)
    latency={}
    for field in ('blind_forward_ms','gyro_forward_ms','gtgyro_forward_ms','causal_map_ms','oracle_map_ms'):
        v=np.array([f[field] for f in frames]);latency[field]=dict(n=len(v),p50=float(np.median(v)),p95=float(np.quantile(v,.95,method='inverted_cdf')),mean=float(v.mean()))
    return dict(methods=qm,latency_cpu_ms=latency,trajectory_cases=len(rows),independent_seeds=3,matched_input_frames=len(frames),
                native_shutter_counts=dict(Counter(f['exposure_ms'] for f in frames)),total_eligible=sum(r['tracking_support']['eligible'] for r in rows),
                causal_packet_age_relative_to_close_ms_minmax=[float(a) for a in (min((f['causal_cutoff_sim_s']-f['last_gyro_measured_s'])*1000 for f in frames),max((f['causal_cutoff_sim_s']-f['last_gyro_measured_s'])*1000 for f in frames))],
                official_weights=weights,device='CPU',affinity=list(os.sched_getaffinity(0)),threads=torch.get_num_threads(),torch_version=torch.__version__)


if __name__=='__main__':
    path=ROOT/'scores';path.mkdir(exist_ok=True);models,weights=build();rows=[]
    for i,(s,b) in enumerate((s,b) for s in SEEDS for b in BRANCHES):
        name=s+'-'+b;row=case_score(name,models,i);save(path/(name+'.json'),row);rows.append(row)
        print(name,'native RGB & IMU SHA verified; eligible',row['tracking_support']['eligible'],flush=True)
    save(ROOT/'results.json',aggregate(rows,weights))
