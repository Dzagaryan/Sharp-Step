"""Stage-level first-call diagnosis, in a new CPU process with synthetic patient-zero input."""
import json,time
from decoder import *
def trial():
    torch.set_num_threads(3)
    fast=Fast();fast.load_selector()
    rng=np.random.default_rng(119829);raw=rng.integers(12,240,(216,384,3),dtype=np.uint8)
    previous=np.roll(raw,1,axis=1)
    pose=(np.linspace(-.01,.01,5)[:,None]*[[.03,.02,0.,.5,-.7,1.2]]).astype('f4')
    stages=[]
    per=[]
    def stamp(name):stages.append((name,time.perf_counter_ns()))
    for j in range(8):
        stages.clear();stamp("start")
        base=filter_rgb(raw,1000,20);stamp('photon')
        change=mean_rgb_change(raw,previous);stamp('gate')
        tr=ex.paths(pose,CENTERS);stamp('projection')
        f=features(raw,previous,base,tr);stamp('selector_features')
        gain=fast.selector.predict(f);stamp('selector_predict')
        ids=np.flatnonzero(gain>0);ids=ids[np.argsort(-gain[ids],kind='stable')[:12]];stamp('rank')
        patches=core_predict(fast.net,fast.reg,raw,base,tr,ids,halo=True,timers=stages)
        out=add_patches(base,ids,patches);stamp('stitch')
        per.append(dict(tiles=len(ids),total=(stages[-1][1]-stages[0][1])/1e6,
            stage={k:(s2-s1)/1e6 for (_,s1),(k,s2) in zip(stages,stages[1:])}))
    print(json.dumps(per,indent=2))
if __name__=='__main__':trial()
