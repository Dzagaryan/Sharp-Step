"""Post-hoc projection onto measured sharp-minus-noiseless-long-exposure direction."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parent/'compact-confirm'
SECOND=BASE/'loss-study/independent-90'
methods=('candidate','inverse_weighted','deepgyro','rgb','photon')
bins=('lower','strong')
def main():
    assert json.loads((ROOT/'look-90.json').read_text())['assigned']==90
    cutoff=json.loads((BASE/'diagnostics.json').read_text())['thresholds']['blur_trail_p75_train_tertile_px']
    total={g:{m:np.zeros(5,dtype='f8') for m in methods} for g in bins}
    with np.load(HERE/'frame-deltas.npz') as f:
        strong=f['trail'].reshape(90,10)>=cutoff
    for i in range(1,91):
        key=f'{i:03}'
        with np.load(ROOT/f'frames/{key}.npz') as f:
            raw=f['raw'].astype('f4');sharp=f['sharp'].astype('f4')
        direction=sharp-raw
        axis=np.sum(direction**2,axis=(1,2,3),dtype='f8')
        assert np.all(axis>0)
        for directory,group in [(ROOT/'scores/rgb',['candidate','deepgyro','rgb','photon']),(SECOND/'rgb',['inverse_weighted'])]:
            with np.load(directory/f'{key}.npz') as f:
                for m in group:
                    img=f[m].astype('f4');r=img-sharp
                    coeff=np.sum((img-raw)*direction,axis=(1,2,3),dtype='f8')/axis
                    energy=np.sum(r**2,axis=(1,2,3),dtype='f8')
                    aligned=axis*(coeff-1)**2
                    for j in range(10):
                        name=bins[int(strong[i-1,j])]
                        total[name][m]+=np.array([coeff[j]*axis[j],axis[j],aligned[j],energy[j],r[j].size])
    out={}
    for name in bins:
        out[name]={}
        for m,(proj,axis,ali,energy,n) in total[name].items():
            out[name][m]=dict(surface_weighted_blur_projection_coefficient=proj/axis,
                          total_mse=energy/n,parallel_to_correction_mse=ali/n,orthogonal_mse=(energy-ali)/n)
    (HERE/'blur-projection.json').write_text(json.dumps(out,indent=1)+'\n')
    print(json.dumps(out))
if __name__=='__main__':main()
