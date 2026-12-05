"""One registered shutter substitution on exactly two recorded PhysX trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
import cv2
import numpy as np
R=Path(__file__).resolve().parent
RUNS=R.parent
ORIG=RUNS/'north-star-requested-exposure-dev-v1'
sys.path.insert(0,str(ORIG))
import exposure
op=exposure.optics
KEYS=('H','H18','HP')
def case(name):
    PHYS=exposure.PHYSICS
    data=op.read(ORIG/'scores'/(name+'.json'));prev=op.read(exposure.PREVIOUS/'scores'/(name+'.json'))
    settings=op.read(PHYS/'cases'/name/'choices.json')['frames'];packets=op.read(PHYS/'cases'/name/'bus.json')['events']
    spec=next(x for x in op.read(PHYS/'design.json')['clips'] if name.startswith(x['clip_id']+'-'))
    ch,pose=op.load_motion(PHYS/'cases'/name);cam=op.Camera(spec['scene_seed'],'go',1e9,1)
    frames=[];window_inputs=[];witness=[];stacked={k:[] for k in KEYS};processed={k:hashlib.sha256() for k in KEYS};raw_pack={k:hashlib.sha256() for k in KEYS}
    try:
        for f in range(12,24):
            source=data['frames'][f];orig=prev['frames'][f];setup=settings[f]
            c=(f+.5)/30;cut=np.floor((c-.020)*200+1e-8)/200
            assert source['frame']==f and abs(source['nominal_lock_s']-cut)<1e-12 and source['center_s']==c
            known=[m for m in packets if m['kind']=='observer_received' and m['sim_s']<=cut+1e-10]
            h,proxy,short,_,_=exposure.decide(ch,c,cut,known,'H')
            hp,proxy2,short2,active,receipt=exposure.decide(ch,c,cut,known,'HP')
            assert proxy==proxy2==source['score_full20'] and short==short2
            assert h==source['ms']['H'] and hp==source['ms']['HP']
            assert (receipt['packet']['plan_id'] if receipt else None)==source['receipt_id']==setup['receipt_id'] and active==setup['plan_active']
            post,ready=op.predict(ch,'S',cut,True,True);assert op.fp(post)==orig['post_pose_sha']
            p,r=pose(np.array([c]));cam.world.view.atlas=cam.world.atlas['go'];cam.world.view.paint(p[0],r[0])
            sharp=op.to_uint8(cam.world.view.linear);depth=cam.world.view.depth.copy()
            assert op.fp(sharp)==source['sharp_sha'] and op.fp(depth)==source['depth_sha']
            digests={};ps={};gray={};capture={};enh={}
            for ms in (10,20):
                noisy,csha=cam.image(pose,c,ms,f,independent=True);capture[ms]=noisy
                filtered=op.filter_rgb(noisy,1000,ms);out=op.baseline.post_image(noisy,ms,post);enh[ms]=out
                digests['clean'+str(ms)]=csha
                for channel,img in [('raw',noisy),('wiener',filtered),('sensor_post',out)]:
                    key=channel+str(ms);digests[key]=op.fp(img);ps[key]=op.psnr(img,sharp)
                    if channel=='sensor_post':gray[key]=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
            assert digests==source['rgb_sha'] and ps==source['full_crop_db'],(name,f)
            choices=dict(H=h,H18=hp if f==18 else h,HP=hp)
            for k,ms in choices.items():
                err=enh[ms].astype('i2')-sharp.astype('i2')
                stacked[k].append([float((err.astype('f8')**2).mean()),float((err[8:-8,8:-8].astype('f8')**2).mean())])
                processed[k].update(enh[ms]);raw_pack[k].update(capture[ms])
            frames.append(dict(frame=f,ms=choices,full_crop_db=ps))
            window_inputs.append(dict(gray=gray,sharp=cv2.cvtColor(sharp,cv2.COLOR_RGB2GRAY),depth=depth,pos=p[0],rot=r[0]))
            evidence=dict(frame=f,center_s=c,nominal_lock_s=float(cut),actual_call_s=source['actual_call_s'],pre_score=float(proxy),
                post_pose_sha=op.fp(post),post_ready=bool(ready),source=receipt,choices=choices,sharp_sha=op.fp(sharp),depth_sha=op.fp(depth),images=digests,
                selected_sensor_rgb_sha={k:digests['sensor_post'+str(ms)] for k,ms in choices.items()})
            witness.append(evidence)
    finally:cam.close()
    with patch.object(op,'ARMS',KEYS),patch.object(op,'POST',('sensor_post',)):
        w=op.window(frames,window_inputs)
    old=data['windows'][1];assert all(w[k]==old[k] for k in ('first','candidates','visible','eligible'))
    assert w['eligible']>0
    metrics={}
    for k in KEYS:
        m=w['methods'][k+'/sensor_post']
        if k in ('H','HP'):assert m==old['methods'][k+'/sensor_post'],(name,k,m,old['methods'][k+'/sensor_post'])
        pooled=10*np.log10(255**2/np.mean(stacked[k],axis=0))
        metrics[k]=dict(**m,pooled_full_db=float(pooled[0]),pooled_crop8_db=float(pooled[1]),raw12_sha=raw_pack[k].hexdigest(),sensor_post12_sha=processed[k].hexdigest())
    gains={}
    for k in ('H18','HP'):
        x=metrics[k];h=metrics['H'];gains[k]=dict(error_reduction_px192=h['epe']-x['epe'],retention_difference_pp=100*(x['retention']-h['retention']),
            full_gain_db=x['full_db']-h['full_db'],crop8_gain_db=x['crop_db']-h['crop_db'])
    return dict(case=name,metrics=metrics,contrasts_to_H=gains,coverage={k:w[k] for k in ('first','candidates','visible','eligible')},
                changed_full_schedule=[f['frame'] for f in frames if f['ms']['H']!=f['ms']['HP']],
                changed_single_schedule=[f['frame'] for f in frames if f['ms']['H']!=f['ms']['H18']],frames=witness)
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('output',type=Path);a=cli.parse_args()
    result={k:case(k) for k in ('dense-02-A','dense-02-Z')}
    a.output.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
