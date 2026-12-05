"""Re-create the original camera TRAIN sites while retaining signed RAW and real history."""
import sys
import tarfile
import cv2
import numpy as np
from api import HERE,PARENT,BASE,History
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,MISSIONS,LEVELS,module,save_json
acq=module('student_camera_source',PARENT/'acquire.py')

def geometry(mission):
    attrs,sensor=acq.read(acq.CACHE/mission,'hdr_front',['timestamp','sequence_id'])
    K=np.array(attrs['camera_info']['K'],dtype=float).reshape(3,3);K[:2]/=4;K[:2,2]-=.375
    X,Y=cv2.fisheye.initUndistortRectifyMap(K,np.array(attrs['camera_info']['D']),np.eye(3),K,(480,320),cv2.CV_32FC1)
    return X[52:268,48:432],Y[52:268,48:432],sensor

def signal(arch,start,X,Y):
    frames=[]
    for i in range(start,start+12):
        b=arch.extractfile(f'hdr_front/{i:06d}.jpeg').read()
        rgb=cv2.imdecode(np.frombuffer(b,'u1'),cv2.IMREAD_COLOR)[:,:,::-1].astype('f4')/255.
        lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
        frames.append(cv2.remap(cv2.resize(lin,(480,320),interpolation=cv2.INTER_AREA),X,Y,cv2.INTER_LINEAR))
    return np.stack(frames).clip(0,1)

def capture(ref,seed,serial,start,l,ms):
    sites=np.stack([acq.mosaic(v) for v in ref]);dose=l*ms/8
    rng,_,crops=[np.random.default_rng(s) for s in np.random.SeedSequence([seed,serial,start,l]).spawn(3)]
    noise=(rng.poisson(sites*dose)+rng.normal(0.,3.,sites.shape))/dose
    return np.rint(128+3840*noise).clip(0,4095).astype('u2'),crops

def prepare(mission):
    X,Y,sensor=geometry(mission);serial=MISSIONS.index(mission)
    with tarfile.open(acq.CACHE/mission/'hdr_frames.tar') as arch:
        for start in DESIGN['train']:
            dst=HERE/'patches'/mission/f'{start}.npy'
            if dst.is_file():continue
            dst.parent.mkdir(parents=True,exist_ok=True)
            out=np.lib.format.open_memmap(dst.with_suffix('.tmp.npy'),mode='w+',dtype='f2',shape=(360,20,20,13))
            ref=signal(arch,start,X,Y);j=0;ts=sensor['timestamp'][start:start+12]-sensor['timestamp'][0]
            with np.load(PARENT/'data/train'/mission/f'{start}.npz') as ar:
                gt=ar['y'];saved=ar['x']
            for l,ms in LEVELS:
                codes,crops=capture(ref,931145,serial,start,l,ms);history=History()
                for i,(code,t) in enumerate(zip(codes,ts)):
                    feats=history.update(code,t,l,ms)
                    for _ in range(10):
                        x=int(crops.integers(87))*4;y=int(crops.integers(45))*4
                        assert np.array_equal(ref[i,y:y+40,x:x+40].astype('f2'),gt[j])
                        observed=acq.to8((code[y:y+40,x:x+40].astype('f4')-128)*255/3840)
                        assert np.array_equal(acq.mosaic(saved[j,:,:,:3]),observed)
                        out[j]=feats[y//2:y//2+20,x//2:x//2+20];j+=1
            del out;dst.with_suffix('.tmp.npy').replace(dst)
        print(mission,'packed',flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for m in MISSIONS[int(sys.argv[1])::int(sys.argv[2])]:prepare(m)
