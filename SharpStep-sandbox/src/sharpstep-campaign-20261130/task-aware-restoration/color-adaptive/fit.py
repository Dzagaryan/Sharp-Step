import sys,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
from portable import filter_rgb,restore_color,signal,BOUNDARIES
sys.path.insert(0,str(HERE.parent/'color-natural'))
# Restore the local package in sys.modules; data loader uses the same unchanged Photon primitives.
from measure import PHOTOS,CAMS,images,target,as8
def fit():
    cv2.setNumThreads(1);stats={}
    for budget in (625,2500):
        aa=[];ab=[]
        for ix,tag in enumerate((*PHOTOS,*CAMS)):
            frames=list(images(tag));den=np.zeros(6);num=np.zeros(6)
            for frame,im in frames:
                y=target(im);intensity=y.astype('f8')/255
                for rep in range(4):
                    rng=np.random.default_rng([43811517,ix,frame,budget,rep])
                    obs=as8((rng.poisson(budget*intensity)+rng.normal(0,3,intensity.shape))/budget)
                    p=filter_rgb(obs,budget*8/20,20);delta=restore_color(p).astype('f4')-p
                    error=y.astype('f4')-p
                    idx=np.digitize(signal(p,budget),BOUNDARIES).ravel()
                    den+=np.bincount(idx,weights=np.sum(delta*delta,axis=2).ravel(),minlength=6)
                    num+=np.bincount(idx,weights=np.sum(delta*error,axis=2).ravel(),minlength=6)
            aa.append(den/(4*len(frames)*216*384));ab.append(num/(4*len(frames)*216*384))
        den=np.mean(aa,axis=0);num=np.mean(ab,axis=0);prior=den.sum()*.01/6;glob=np.clip(num.sum()/den.sum(),0,1)
        local=np.clip((num+prior*glob)/(den+prior),0,1)
        stats[budget]=dict(local=local.tolist(),global_=float(glob),den=den.tolist(),num=num.tolist())
        stats[budget]['global']=stats[budget].pop('global_')
    dest=HERE/'portable/calibration.json';dest.write_text(json.dumps(stats,indent=1)+'\n')
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    src=['fit.py','validate.py','PROTOCOL.md','design.json',*[str(p.relative_to(HERE)) for p in sorted((HERE/'portable').glob('*.py'))],'portable/calibration.json']
    lock=dict(utc=datetime.now(timezone.utc).isoformat(),source_sha={s:sha(HERE/s) for s in src},development=[*PHOTOS,*CAMS])
    (HERE/'FROZEN.json').write_text(json.dumps(lock,indent=1)+'\n')
    print({k:(v['global'],v['local']) for k,v in stats.items()})
if __name__=='__main__':fit()
