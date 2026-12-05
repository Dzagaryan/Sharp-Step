"""Local training bank formed by full parent calls before crop extraction."""
import json
import sys
import tarfile
import time
import cv2
import numpy as np
import torch
from core import HERE,PARENT,BASE,PREVIOUS,Features,export_other
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,MISSIONS,LEVELS,module,save_json
sys.path.insert(0,str(PREVIOUS))
source=module('anchored_original_raw_prepare',PREVIOUS/'prepare.py')
def build(lane,lanes):
    cv2.setNumThreads(1);torch.set_num_threads(1)
    while not (HERE/'parents/holdout.pt').is_file():time.sleep(1)
    for m in MISSIONS[lane::lanes]:
        fold=next(f for f,v in DESIGN['folds'].items() if m in v)
        X,Y,sen=source.geometry(m)
        with tarfile.open(source.acq.CACHE/m/'hdr_frames.tar') as arch:
            for start in DESIGN['train']:
                path=HERE/'patches'/m/f'{start}.npy'
                if path.is_file():continue
                path.parent.mkdir(parents=True,exist_ok=True)
                ts=sen['timestamp'][start:start+12]-sen['timestamp'][0];ref=source.signal(arch,start,X,Y)
                out=np.lib.format.open_memmap(path.with_suffix('.tmp.npy'),mode='w+',dtype='f2',shape=(360,20,20,29))
                old=np.load(PREVIOUS/'patches'/m/f'{start}.npy',mmap_mode='r')
                j=0
                for l,ms in LEVELS:
                    c,r=source.capture(ref,931145,MISSIONS.index(m),start,l,ms);front=Features(fold)
                    for i,(code,t) in enumerate(zip(c,ts)):
                        _,feat=front.frame(code,t,l,ms)
                        for _ in range(10):
                            x=int(r.integers(87))*2;y=int(r.integers(45))*2
                            patch=feat[y:y+20,x:x+20];out[j]=patch
                            assert np.array_equal(old[j,:,:,:4],patch[:,:,24:28].astype('f2'))
                            j+=1
                del out;path.with_suffix('.tmp.npy').replace(path)
            print(m,'complete',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='export':
        torch.set_num_threads(1);export_other()
    else:build(int(sys.argv[1]),int(sys.argv[2]))
