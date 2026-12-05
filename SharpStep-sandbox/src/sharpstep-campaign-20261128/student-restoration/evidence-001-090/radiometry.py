"""Independently recompute errors from archived pixels, after the authorized first look."""
from pathlib import Path
import json
import numpy as np
from skimage.metrics import structural_similarity

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parent/'compact-confirm'
ALT=STUDY/'loss-study/independent-90'
def read(p):
    return json.loads(p.read_text())
def main():
    assert read(ROOT/'look-90.json')['assigned']==90
    maxima={m:0. for m in ('sse','mse','n','psnr','crop8','ssim')}
    count=0
    ssims=0
    for i in range(1,91):
        key=f'{i:03}'
        with np.load(ROOT/f'frames/{key}.npz') as f:
            truth=f['sharp'].astype('i4')
            ids=f['frame_id']
        for base,fname,record in [(ROOT,'scores/rgb','scores'),(ALT,'rgb','rows')]:
            rows=read(base/record/f'{key}.json')
            with np.load(base/fname/f'{key}.npz') as z:
                for name in sorted(set(z.files)-{'frame_id'}):
                    series=z[name]
                    for img,y,row,frame in zip(series,truth,rows,ids):
                        ref=row['methods'][name]
                        sq=np.square(img.astype('i4')-y)
                        n=sq.size;energy=int(sq.sum(dtype='i8'));mse=energy/n
                        center=sq[8:-8,8:-8]
                        center_mse=center.sum(dtype='i8')/center.size
                        actual=dict(n=n,sse=energy,mse=mse,psnr=float(10*np.log10((255.*255.)/mse)),
                                    crop8=float(10*np.log10((255.*255.)/center_mse)))
                        if frame==52:
                            actual['ssim']=float(np.mean([structural_similarity(img[:,:,c],y[:,:,c].astype('u1'),
                                        data_range=255,channel_axis=None) for c in range(3)]))
                            ssims+=1
                        for metric,val in actual.items():
                            maxima[metric]=max(maxima[metric],abs(val-ref[metric]))
                        count+=1
    assert count==5400 and ssims==540 and max(maxima.values())<1e-10
    out=dict(all_full_rgb_outputs=count,ssim_recalculated_frame52_all_routes_methods=ssims,
             maximum_absolute_reproduction_error=maxima,formula='integer RGB samples, squared differences summed in int64; full and symmetrical eight-pixel crop; SSIM independently averaged over three channels on frame 52 of each route')
    (HERE/'pixel-audit.json').write_text(json.dumps(out,indent=1)+'\n')
    print(json.dumps(out))
if __name__=='__main__':main()
