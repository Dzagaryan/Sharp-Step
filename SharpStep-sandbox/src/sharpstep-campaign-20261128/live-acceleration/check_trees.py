import json,time
import numpy as np
from decoder import *
from trees import FixedTrees
from data import cases
if __name__=='__main__':
    torch.set_num_threads(3);fast=Fast();fast.load_selector()
    sr,cr=fast.selector,fast.reg
    s,c=FixedTrees(sr),FixedTrees(cr)
    rows=[]
    for route,i,img,prev,ref,pose in cases('validation'):
        traj=ex.paths(pose,CENTERS);base=filter_rgb(img,1000,20)
        f=features(img,prev,base,traj);sp=sr.predict(f);fp=s.predict(f)
        np.testing.assert_array_equal(sp,fp)
        fast.selector,fast.reg=sr,cr;start=time.perf_counter_ns()
        old,n=fast.apply(img,prev,pose,12);m1=(time.perf_counter_ns()-start)/1e6
        fast.selector,fast.reg=s,c;start=time.perf_counter_ns()
        new,n2=fast.apply(img,prev,pose,12);m2=(time.perf_counter_ns()-start)/1e6
        assert n==n2;np.testing.assert_array_equal(old,new)
        rows.append(dict(route=route,i=i,n=n,sklearn_ms=m1,fixed_ms=m2))
    (HERE/'tree-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
