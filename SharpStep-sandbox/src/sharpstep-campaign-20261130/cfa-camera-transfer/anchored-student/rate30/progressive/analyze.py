"""Recompute the admission rule, same-frame optical oracle, and actual 12D command error."""
from pathlib import Path
import json
import sys
import time
import cv2
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
EP=HERE.parents[3]/'mosaic-fusion/endpoint';ROOT=EP.parent/'confirm'
sys.path.insert(0,str(HERE.parents[1]/'portable'))
from camera_residual import CameraResidual,configure_cpu
from camera_residual.operator import parent
sys.path.insert(0,str(EP.parents[1]/'deadline-optics'))
from replay import actor
def read(p):return json.loads(p.read_text())
def psnr(a,b):
    e=np.mean((a.astype('f4')-b)**2,dtype='f8');return float(10*np.log10(255**2/max(e,1e-10)))
def joint(rec,sim,centers,model):
    times=np.array([r['nominal']-rec['motor'][0]['nominal'] for r in rec['motor']])*1e-9+np.floor(centers[0]*50)/50-.020
    ix=np.searchsorted(sim['time'],times-1e-6);assert np.max(abs(sim['time'][ix]-times))<1e-5
    releases=centers+.012;mask=(times>=releases[0]-1e-10)&(times<=centers[-1]+1/30+1e-10)
    ideal=[];previous=None
    with torch.inference_mode():
        for j,t in enumerate(times):
            x=sim['obs'][ix[j]].copy();valid=[i for i in np.flatnonzero(releases<=t+1e-10) if rec['frames'][i]['visible']]
            if valid:x[11]=np.clip(-2.4*(rec['frames'][valid[-1]]['truth'][0]-191.5)/276.,-.7,.7)
            if previous is not None:x[36:48]=previous
            previous=model(torch.from_numpy(x)[None])[0].numpy();ideal.append((previous*sim['scale']+sim['offset'])[sim['order']])
    qs=np.array([r['joints'] for r in rec['motor']]);return float(np.sqrt(np.mean((qs[mask]-np.asarray(ideal)[mask])**2,axis=1)).mean()),int(sum(mask))
def main(stage):
    d=read(HERE/'design.json');keys=d[stage];modes=d['modes'];configure_cpu(1);model=actor()
    while len(list((HERE/stage).glob('*/*.json')))<len(keys)*6:time.sleep(1)
    group={k:[] for k in modes};totals={k:dict(frames=0,base_published=0,revision_published=0,revision_ids_actually_used=0,base_ids_actually_used=0,late_revisions_skipped=0,commands=0,scored_ticks=0) for k in modes}
    oracle={k:[] for k in modes};check_colors=0;worlds={}
    for w in keys:
        per={k:[] for k in modes}
        for st in d['starts']:
            records={k:read(HERE/stage/w/f'{st}-{k}.json') for k in modes}
            ref=records['base1'];pt=ref['point']
            with np.load(ROOT/'images'/w/f'{st}.npz') as raw,np.load(ROOT/'labels'/w/f'{st}.npz') as labels:
                centers=raw['centers'];gt=labels['sharp'];sensor=raw['raw_50'];base=parent('train');more=CameraResidual('train','optimized')
                b=np.stack([base.process(code,t,50,20) for code,t in zip(sensor,centers)]);a=np.stack([more.process(code,t,50,20) for code,t in zip(sensor,centers)])
            actor_dir=EP if stage=='development' else EP.parent/'tiny-isp'
            with np.load(actor_dir/'actors'/f'{w}.npz') as sim:
                for k,r in records.items():
                    assert r['point']==pt and len(r['frames'])==12
                    jerr,n=joint(r,sim,centers,model);frames=r['frames'];motor=r['motor']
                    rx={tuple((v['i'],v['slot'])):v for v in r['logs']}
                    base_ids={v['fid'] for v in motor if v['fid']>=0 and v['slot']==0}
                    refine_ids={v['fid'] for v in motor if v['fid']>=0 and v['slot']==1}
                    refinements={f for f,version in rx if version==1}
                    counts=totals[k];counts['frames']+=12;counts['commands']+=len(motor);counts['scored_ticks']+=n;counts['base_published']+=sum(ver==0 for _,ver in rx)
                    counts['revision_published']+=len(refinements);counts['revision_ids_actually_used']+=len(refine_ids);counts['base_ids_actually_used']+=len(base_ids)
                    counts['late_revisions_skipped']+=len(r['skipped_revisions'])
                    if k=='progressive':assert len(refinements)+len(r['skipped_revisions'])==12
                    assert all(rx[(v['fid'],v['slot'])]['crc']==v['crc'] for v in motor if v['fid']>=0)
                    assert all(x['feature_recv'] is None or x['feature_recv']<=x['nominal'] for x in motor)
                    assert all((u['fid'],u['slot'])<=(v['fid'],v['slot']) for u,v in zip(motor,motor[1:]))
                    own=[];actual=[];latest=[];max_own=[];max_buffer=[];gain_own=[];gain_buffer=[]
                    for f in frames:
                        i=f['i'];q=f['buf_fid']
                        if k!='base2':
                            assert abs(f['own_base_db']-psnr(b[i],gt[i]))<.00005;check_colors+=1
                        own.append(f.get('own_revision_db',f['own_base_db']));actual.append(f['buf_db'])
                        ma=max(psnr(a[i],gt[i]),psnr(b[i],gt[i]));max_own.append(ma);gain_own.append(ma-psnr(b[i],gt[i]))
                        ba=psnr(b[q],gt[i]) if q>=0 else f['buf_db'];mx=max(ba,psnr(a[q],gt[i])) if q>=0 else ba
                        max_buffer.append(mx);gain_buffer.append(mx-ba)
                    per[k].append([np.mean([f['fresh'] for f in frames]),np.mean(actual),np.mean(own),np.mean([f['buf_epe'] for f in frames]),
                        np.mean([f['buf_ret'] for f in frames]),jerr,len(refine_ids),np.mean([f['own_epe'] for f in frames])])
                    oracle[k].append([np.mean(max_own),np.mean(max_buffer),np.mean(gain_own),np.mean(gain_buffer)])
        worlds[w]={k:np.mean(v,0).tolist() for k,v in per.items()}
        for k in modes:group[k].append(np.mean(per[k],0))
    arr={k:np.array(v) for k,v in group.items()};mean={k:v.mean(0) for k,v in arr.items()}
    draw=np.random.default_rng(3582729).integers(len(keys),size=(12000,len(keys)));contrasts={}
    for k in ('base1','base2'):
        dif=arr['progressive']-arr[k];contrasts[k]=dict(mean=dif.mean(0).tolist(),ci=np.quantile(dif[draw].mean(1),[.025,.975],axis=0).T.tolist())
    c=mean['progressive'];b=[mean[k] for k in ('base1','base2')]
    gates=dict(used_rgb=bool(c[1]>=max(v[1] for v in b)+.015),timely=bool(c[0]>=max(v[0] for v in b)-1/(len(keys)*24)-1e-12),
        applied_epe=bool(c[3]<=min(v[3] for v in b)+.020),refinements=totals['progressive']['revision_ids_actually_used']>=12)
    if stage!='development':gates['lower_both']=all(z['ci'][1][0]>0 for z in contrasts.values())
    result=dict(stage=stage,assigned_worlds=keys,cases=len(keys)*6,admitted=all(gates.values()),gates=gates,
        metric_columns=['own_action_fraction_by_deadline','used_rgb_db','own_latest_produced_db','used_epe_px192','retention','joint_rms_to_ideal_rad','refine_ids_used_per_window','own_base_epe_px192'],
        means={k:v.tolist() for k,v in mean.items()},counts=totals,progressive_minus=contrasts,by_world=worlds,
        oracle_columns=['max_own_db','max_same_id_buffer_db','max_own_gain_vs_base','max_same_id_buffer_gain_vs_base'],
        optical_oracle={k:np.mean(v,0).tolist() for k,v in oracle.items()},base_color_verifications=check_colors)
    p=HERE/(stage+'.json');tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=1)+'\n');tmp.replace(p)
if __name__=='__main__':main(sys.argv[1])
