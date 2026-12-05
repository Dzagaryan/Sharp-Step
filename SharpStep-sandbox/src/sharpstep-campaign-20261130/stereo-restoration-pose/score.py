"""Score independent estimates without handing evaluation poses or scene IDs to the VO frontend."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from common import HERE,BASE,SOURCE,optics,read,write,specs,gray,neural,sequence,reference,build,module
from pose import estimate,initialize

CLASSIC=('single','pair','pair_conf','recursive','three','four','four_detail')
LIGHTS=(50,200,1000)
JOINT={50:20,200:20,1000:12}
RGB_OPT={50:(20,'video'),200:(12,'motion'),1000:(8,'motion')}

def dev_methods(light):
    c={f'{ms}-{m}' for ms in (4,8,12,20) for m in CLASSIC}
    return c|{f'{JOINT[light]}-{m}' for m in ('rgb','video','motion','task')}|{f'{RGB_OPT[light][0]}-{RGB_OPT[light][1]}'}

def metric(result,ref):
    if result['ok']:
        orientation=(Rotation.from_rotvec(ref['rot']).inv()*Rotation.from_rotvec(result['orientation'])).magnitude()
        translation=np.linalg.norm(ref['trans']-result['translation'])
        result.update(orientation_deg=float(np.rad2deg(orientation)),translation_mm=float(1000*translation))
    else: result.update(orientation_deg=None,translation_mm=None)
    return result

def process(seq,right,anchors):
    own=initialize(seq[0],right)
    return {'own':estimate(seq,own),'fixed':estimate(seq,anchors)}

def outputs(raw,right,light,ms,centers,sensors,models,requested):
    names={k.split('-',1)[1] for k in requested if k.startswith(str(ms)+'-')}
    if not names:return
    p=[optics.filter_rgb_exact(t,light,ms) for t in raw]
    pr=optics.filter_rgb_exact(right,light,ms)
    rp=cv2.cvtColor(pr,cv2.COLOR_RGB2GRAY)
    if 'single' in names:yield 'single',gray(p),rp
    if (set(CLASSIC)-{'single'})&names:
        result=build(p,light*ms/8.)
        for m in CLASSIC[1:]:
            if m in names:yield m,gray(result[m]),rp
        del result
    if {'bm3d','bm3d_four','bm3d_four_detail'}&names:
        operator=module('confirmed_twopass_bm3d',BASE/'variance-bm3d/operator_bm3d.py')
        all_raw=np.concatenate([raw,right[None]],axis=0)
        full=operator.apply(all_raw,light,ms,.7)
        first_right=gray(full[-1:])[0]
        merged=build(full[:-1],light*ms/8.)
        for m,frames in [('bm3d',full[:-1]),('bm3d_four',merged['four']),('bm3d_four_detail',merged['four_detail'])]:
            if m in names:yield m,gray(frames),first_right
    network={m:net for m,net in models.items() if m in names}
    if network:
        left=sequence(raw,*sensors,centers,light,ms)
        r=sequence(right[None],*sensors,centers[:1],light,ms)
        both=np.concatenate([left,r],axis=0)
        for m,images in neural.output(network,both,light,ms).items():
            g=gray(images)
            yield m,g[:-1],g[-1]

def clip(phase,spec,models,selection):
    key=spec['clip_id']
    source=SOURCE[phase]/'images'/key
    dest=HERE/'records'/phase/key
    location=HERE/'captures'/phase/key
    windows=read(location/'complete.json')['windows']
    assert windows==read(source/'complete.json')['windows']
    if windows:
        with np.load(SOURCE[phase]/'motion'/(key+'.npz')) as z:sensors=reference.sensors(z)
    for start in windows:
        for light in LIGHTS:
            target=dest/f'{start}-{light}.json'
            if target.is_file():continue
            requested=dev_methods(light) if phase=='dev' else set(selection[str(light)]['methods'])
            with np.load(source/f'{start}.npz') as left, np.load(location/f'{start}.npz') as right:
                centers=left['centers'][1:]
                np.testing.assert_array_equal(centers,right['centers'])
                sharp=gray(left['sharp'][1:]);rsharp=gray(right['sharp'][None])[0]
                base=gray([optics.filter_rgb_exact(left[f'raw_{light}_8'][-12],light,8)])[0]
                br=gray([optics.filter_rgb_exact(right[f'raw_{light}_8'],light,8)])[0]
                anchors=initialize(base,br)
                bank={'sharp':process(sharp,rsharp,anchors)}
                for ms in (4,8,12,20):
                    for m,g,h in outputs(left[f'raw_{light}_{ms}'][-12:],right[f'raw_{light}_{ms}'],light,ms,centers,sensors,models,requested):
                        bank[f'{ms}-{m}']=process(g,h,anchors)
                assert set(bank)==requested|{'sharp'}
                ref={k:right[k] for k in ('rot','trans')}
                hold=dict(ok=True,reason='hold',orientation=[0.,0.,0.],translation=[0.,0.,0.],initial=0,inliers=0,tracks=0)
                bank['hold']={'own':hold.copy(),'fixed':hold.copy()}
                out={name:{policy:metric(v,ref) for policy,v in obs.items()} for name,obs in bank.items()}
            write(target,dict(clip=key,window=start,light=light,methods=out,common_anchors=len(anchors[0]),
                 reference=dict(rotation_vector=ref['rot'].tolist(),translation_m=ref['trans'].tolist())))
    write(dest/'complete.json',dict(clip=key,windows=windows))
    print(phase,key,flush=True)

def lane(entry):
    i,phase,smoke=entry
    os.sched_setaffinity(0,{(10,12,14)[i]});cv2.setNumThreads(1);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    models=neural.weights(841135,('rgb','video','motion','task'))
    selection=None if phase=='dev' else read(HERE/'selection.json')
    rows=specs(phase)[:1] if smoke else specs(phase)
    for spec in rows[i::3]:clip(phase,spec,models,selection)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=SOURCE);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.smoke:lane((0,a.phase,True))
    else:
        with ProcessPoolExecutor(3) as pool:list(pool.map(lane,[(i,a.phase,False) for i in range(3)]))
