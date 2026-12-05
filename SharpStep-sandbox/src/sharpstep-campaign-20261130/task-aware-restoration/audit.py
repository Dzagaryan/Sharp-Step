"""Independent checks on common denominators and the exact image-producing implementation."""
from pathlib import Path
import hashlib
import json
import numpy as np
import cv2
from preserve_photon_luminance import preserve_photon_luminance

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/'sharpstep-campaign-20261128'/'specialist-track'
def read(p):return json.loads(p.read_text())
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def main():
    count=0;points=0;worst=0.
    for k in range(1,31):
        split='train' if k<=15 else 'val'
        for w in (38,98):
            key=f'{k:04}-{w}';scores=read(HERE/split/f'{key}.json')['methods']
            with np.load(OLD/'images'/f'{key}.npz') as d:
                ph,ref,sol=d['photon'],d['sharp'],d['candidate']
            out=np.stack([preserve_photon_luminance(s,p) for p,s in zip(ph,sol)])
            y=np.stack([cv2.cvtColor(img,cv2.COLOR_RGB2GRAY) for img in out])
            oldy=np.stack([cv2.cvtColor(img,cv2.COLOR_RGB2GRAY) for img in ph])
            np.testing.assert_array_equal(y,oldy)
            assert sha(y)==scores['photon']['grayscale_sha']==scores['g0']['grayscale_sha']
            with np.load(OLD/'traces'/f'{key}.npz') as z:
                uv,truth,held=z['all_photon_uv'],z['all_truth'],z['all_photon_held']
                raw=np.linalg.norm(uv[-1]-truth[-1],axis=1)/2
                end=np.minimum(2,np.nan_to_num(raw,nan=2)).mean(dtype='f8')
                np.testing.assert_allclose([end,held[-1].mean()*100],
                    [scores['g0']['all']['epe'],scores['g0']['all']['held']],atol=1e-7,rtol=0)
                points+=len(raw)
            err=np.square(out.astype('i4')-ref)
            for tag,sq in [('psnr',err),('crop8',err[:,8:-8,8:-8])]:
                val=np.mean(10*np.log10(65025./sq.mean(axis=(1,2,3),dtype='f8')))
                worst=max(worst,abs(val-scores['g0'][tag]))
            count+=len(out)
    rng=np.random.default_rng(2057)
    for n in (1,16,63):
        colors=np.zeros((n,n,3),'u1')
        colors[:]=rng.choice([0,1,254,255],size=colors.shape)
        targets=rng.integers(0,256,size=colors.shape,dtype='u1')
        mixed=preserve_photon_luminance(colors,targets)
        np.testing.assert_array_equal(cv2.cvtColor(mixed,cv2.COLOR_RGB2GRAY),cv2.cvtColor(targets,cv2.COLOR_RGB2GRAY))
    assert count==720 and worst<=1e-10
    report=dict(complete_rgb_frames=count,common_geometric_landmarks=points,
            grayscale_matches_photon_every_pixel=True,all_endpoint_and_retention_matches_archived_photon=True,
            max_full_or_crop8_db_recomputation_error=worst,synthetic_gamut_extremes_verified=True)
    (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':main()
