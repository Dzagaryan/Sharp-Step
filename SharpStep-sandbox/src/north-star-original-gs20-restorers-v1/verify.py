"""Independent arithmetic, native historical common-window checks and reproducible frame digests."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from run import (HERE,RUNS,CORPUS,PREDICTIONS,RUN,load_network,restore_frame,rays,FastGSDecoder,read,rgbsha)
import cv2,torch

def archival_common(root,z):
    out=[];key=z['clip'];split=z['split'];gr=z['group']
    if gr=='fast':
        if split=='validation':return []
        src=RUNS/'go2-gs-confirmation-v1'/'test'/(key+'.json')
        mapping={'Fast0':'fast_zero','FastG':'fast_gyro','FastS':'fast_S','FastC':'fast_C','raw':'raw'}
    else:
        src=RUN/(split+'-internal')/(key+'.json');mapping={'RGB3':'rgb','NetS':'S','NetC':'C'}
    old=read(src);src_windows={v['start_frame']:v for v in old['windows']}
    for w in z['windows']:
        if w['first'] not in src_windows:continue
        ref=src_windows[w['first']]
        assert ref['near_visible']==w['geometric'] and ref['near_detected']==w['detected']
        for new,anc in mapping.items():
            q=ref['scores'][anc];v=w['scores'][new];n=w['support']
            assert n==q['near_sharp_eligible']
            crop=np.mean([f['crop'] for f in z['photos'][new][w['first']:w['first']+12] if f['crop'] is not None])
            r=dict(clip=key,first=w['first'],method=new,support=n,epe_diff=None,retention_diff=None,crop_db_diff=float(crop-q['psnr_db']))
            if n:
                r.update(epe_diff=v['epe']-q['near_epe_sum']/n,retention_diff=v['retention']-q['near_tracked']/n)
            out.append(r)
    return out

@torch.inference_mode()
def main():
    cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    nets={s:load_network(RUN/(s+'.pt')) for s in ('rgb','shared')};grid=rays();fast=FastGSDecoder();zero=np.zeros((5,6),'f4')
    # Fixed frame IDs cover cold start, interior and final photo tail on every trajectory.
    checks=[];legacy=[];photo_sha=[]
    for k in (str(i) for i in range(41,61)):
        gr={s:read(HERE/'scores'/s/(k+'.json')) for s in ('fast','net')}
        for z in gr.values():legacy.extend(archival_common(HERE,z))
        with np.load(CORPUS/'frames'/(k+'.npz')) as f:raw=f['blur_20ms']
        with np.load(PREDICTIONS/(k+'.npz')) as p:pose={n:p[n] for n in ('gyro','S_joint','C_joint')}
        for i in (0,17,34,51,68,85,102,119,136,149):
            for name,field in (('Fast0',None),('FastG','gyro'),('FastS','S_joint'),('FastC','C_joint')):
                im=fast.restore(raw[i],zero if not field else pose[field][i]);digest=rgbsha(im)
                assert digest==gr['fast']['photos'][name][i]['sha'];photo_sha.append(digest)
            for name,(net,field) in {'RGB3':('rgb',None),'NetS':('shared','S_joint'),'NetC':('shared','C_joint')}.items():
                use=None if field is None else pose[field][i];im=restore_frame(raw,i,use,grid,nets[net])
                digest=rgbsha(im);assert digest==gr['net']['photos'][name][i]['sha'];photo_sha.append(digest)
            # Functions invoked on a prefix only see causal [i,i-1,i-2] even if the future is absent.
            if i in (0,68,149):
                prefix=raw[:i+1];y=restore_frame(prefix,i,pose['C_joint'][i],grid,nets['shared'])
                assert rgbsha(y)==gr['net']['photos']['NetC'][i]['sha']
        checks.append(k);print(k,flush=True)
    assert len(photo_sha)==1400
    out=dict(trajectories=checks,fresh_frame_callbacks=len(photo_sha),fresh_images_sha=hashlib.sha256(('\n'.join(photo_sha)).encode()).hexdigest(),
             prefix_only_CNN_RGB_histories=60,legacy_n=len(legacy),legacy=legacy)
    (HERE/'verification.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
