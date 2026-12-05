"""Apply frozen models and measure RGB and tracks against the same aperture."""
import json
import pickle
import sys
import cv2
import numpy as np
from aperture_capture import DST, RGB, TRACK, SPECS, save_npz
from methods import track,aggregate
from score_tracks import STARTS, estimate, mean_rgb_change, gray, reference_tracks, SelectiveRestorer, load_model, ARCHIVE, cal
from score import metrics
from render import write_json


def score(spec,model,blind,reg):
    key=spec['clip_id']
    out=DST/'routes'/f'{key}.json'
    if out.exists():
        return
    with np.load(TRACK/'observations'/f'{key}.npz') as z:
        info={k:z[k] for k in ('depth','xyz','world_R_camera','C_joint','S_joint','frame_ids')}
    with np.load(DST/'observations'/f'{key}.npz') as z:
        ids,raw,noisy,sharp=(z[k] for k in ('frame_ids','raw','noisy','sharp'))
    assert np.array_equal(ids,info['frame_ids'])
    rows=[]
    caches={}
    aligned=[]
    for first in STARTS:
        indexes=np.array([np.flatnonzero(ids==i)[0] for i in range(first,first+12)])
        ims={}
        def push(k,img):
            ims.setdefault(k,[]).append(img)
        for j in indexes:
            aligned.append(int(ids[j]))
            for prefix,images,noise in [('clean',raw,False),('noisy',noisy,True)]:
                img=images[j]
                change=mean_rgb_change(img,images[j-1])
                fallback=cal.base_rgb(img,noise)
                if noise:
                    push('photon',fallback)
                for mode,n,r,pose in [('c',model.net,model.reg,info['C_joint'][j]),('s4',model.net,model.reg,info['S_joint'][j]),
                                     ('blind',blind,reg,np.zeros((5,6)))]:
                    push(prefix+'_'+mode,estimate(img,pose,n,r,noise,change,fallback))
        for method,images in ims.items():
            caches.setdefault(method,[]).extend(images)
        ims.update(sharp=sharp[indexes],raw=raw[indexes],noisy_raw=noisy[indexes])
        grays={k:[gray(x) for x in v] for k,v in ims.items()}
        for method in ('raw','clean_c'):
            grays[method+'_smooth']=[cv2.GaussianBlur(x,(0,0),sigmaX=1.,sigmaY=1.,borderType=cv2.BORDER_REFLECT_101) for x in grays[method]]
        detected=reference_tracks(grays['sharp'][0],info['depth'][indexes],info['xyz'][indexes],info['world_R_camera'][indexes])
        with np.load(TRACK/'points'/f'{key}-{first}.npz') as z:
            fixed=z['reference_uv']
        supports={'frozen':fixed,'redetected':detected[0]}
        scores={}
        for name,imgs in grays.items():
            scores[name]={g:aggregate(track(imgs,points,'lk')) for g,points in supports.items()}
        photo={k:[metrics(img,y) for img,y in zip(images,ims['sharp'])] for k,images in ims.items() if k!='sharp'}
        rows.append(dict(start=first,original_visible=fixed.shape[1],redetected=int(detected[1]),
                         redetected_visible=detected[0].shape[1],methods=scores,photo=photo))
    save_npz(DST/'outputs'/f'{key}.npz',dict(frame_ids=np.array(aligned),**{k:np.stack(a) for k,a in caches.items()}))
    write_json(out,dict(clip=key,windows=rows))
    print('scored',key,flush=True)

if __name__=='__main__':
    model=SelectiveRestorer()
    b=load_model(ARCHIVE/'blind.pt')
    with (ARCHIVE/'strength.pkl').open('rb') as f:
        reg=pickle.load(f)['blind']
    for spec in SPECS:
        if len(sys.argv)==1 or spec['clip_id'] in sys.argv[1:]:
            score(spec,model,b,reg)
