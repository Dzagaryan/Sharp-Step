"""Check frequency content, independent camera geometry, smoothing and two trackers."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
TRACK=HERE.parent/'track-confirm'
RGB=HERE.parent/'rgb-confirm'
sys.path.insert(0,str(RGB))
from repair import ClearedScene
from capture import to_uint8
from render import write_json
from methods import high_band,track,aggregate
from geometry import check


def pixel_integrated(camera,pos,rot):
    result=[]
    lens=camera.lens.copy()
    for p,r in zip(pos,rot):
        acc=np.zeros_like(camera.linear,dtype='f8')
        for dx in (-.25,.25):
            for dy in (-.25,.25):
                camera.lens[2:]=lens[2:]+[dx,dy]
                camera.paint(p,r)
                acc+=camera.linear*.25
        result.append(to_uint8(acc))
    camera.lens[:]=lens
    return result


def run(c):
    key=c['clip_id']
    dest=HERE/'routes'/f'{key}.json'
    if dest.exists():
        return
    camera=ClearedScene(RGB/'motion'/f'{key}.npz',c['scene_seed'],True)
    with np.load(TRACK/'observations'/f'{key}.npz') as z:
        ids,depth,xyz,rot,sharp,raw=(z[k] for k in ('frame_ids','depth','xyz','world_R_camera','sharp','raw'))
    with np.load(TRACK/'outputs'/f'{key}.npz') as z:
        cid,C=z['frame_ids'],z['clean_c']
    windows=[]
    for start in (24,69,114):
        ix=np.array([np.flatnonzero(ids==f)[0] for f in range(start,start+12)])
        cx=np.array([np.flatnonzero(cid==f)[0] for f in range(start,start+12)])
        with np.load(TRACK/'points'/f'{key}-{start}.npz') as found:
            known=found['reference_uv']
            prior={k:(found[k+'_held'][-1],found[k+'_error_native'][-1]) for k in ('sharp','raw','clean_c')}
        geo=check(camera,known,depth[ix],xyz[ix],rot[ix])
        rgb=dict(sharp=sharp[ix],raw=raw[ix],clean_c=C[cx],sharp_aperture=pixel_integrated(camera,xyz[ix],rot[ix]))
        images={k:[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in ims] for k,ims in rgb.items()}
        for k in ('sharp','raw','clean_c'):
            images[k+'_smooth']=[cv2.GaussianBlur(x,(0,0),sigmaX=1.,sigmaY=1.,borderType=cv2.BORDER_REFLECT_101) for x in images[k]]
        scored={}
        bands={}
        for name,imgs in images.items():
            bands[name]=float(np.mean([high_band(x) for x in imgs]))
            for kind in ('lk','dis'):
                result=track(imgs,known,kind)
                if name in prior and kind=='lk':
                    held,err=prior[name]
                    np.testing.assert_array_equal(held,result['held'])
                    np.testing.assert_array_equal(np.where(np.isfinite(err),np.minimum(2.,err*.5),2.),result['capped_epe'])
                score={s:aggregate(result,mask) for s,mask in [('all',None),('stable',geo['stable']),('other',~geo['stable'])]}
                scored[kind+'/'+name]=score
        def errors(a):
            return dict(max=float(a.max()),q95=float(np.quantile(a,.95)),mean=float(a.mean()))
        windows.append(dict(start=start,corners=known.shape[1],stable=int(geo['stable'].sum()),
                            projection_px=errors(geo['projection_px']),depth_m=errors(geo['depth_m']),
                            stable_depth_m=errors(geo['depth_m'][:,geo['stable']]) if geo['stable'].any() else None,
                            band=bands,tracks=scored))
    write_json(dest,dict(clip=key,windows=windows))
    print('audited',key,flush=True)


if __name__=='__main__':
    for c in json.loads((RGB/'design.json').read_text())['clips']:
        if len(sys.argv)==1 or c['clip_id'] in sys.argv[1:]:
            run(c)
