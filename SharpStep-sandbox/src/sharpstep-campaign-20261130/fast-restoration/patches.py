from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import numpy as np
from fast import HERE,sequence

s=importlib.util.spec_from_file_location("fixed_patch_pairs",HERE.parent/"temporal-network/patches.py")
prior=importlib.util.module_from_spec(s);s.loader.exec_module(prior)
prior.HERE=HERE
prior.sequence=sequence
# Quarter-resolution representation requires the same spatial phase as full-frame inference.
def crop(img,uv):
    x,y=(np.floor((uv-prior.SIDE/2)/4)*4).astype(int)
    x,y=np.clip([x,y],[0,0],[384-prior.SIDE,216-prior.SIDE])
    return img[y:y+prior.SIDE,x:x+prior.SIDE],uv-[x,y]
prior.crop=crop

def one(spec):
    return prior.generate(spec)

if __name__=="__main__":
    clips=prior.previous.reference.read(prior.SRC/"design.json")["clips"][:30]
    with ProcessPoolExecutor(4) as pool:
        for key in pool.map(one,clips):
            print("cached",key,flush=True)
