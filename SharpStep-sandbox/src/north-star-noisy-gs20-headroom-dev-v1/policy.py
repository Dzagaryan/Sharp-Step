from pathlib import Path
import importlib.util,sys,numpy as np
from register import D,R,rd,dump,spec,orig
src=R/'north-star-original-pre-blur-v1'/'study.py';mod=importlib.util.spec_from_file_location('original_sensor_features',src);s=importlib.util.module_from_spec(mod);mod.loader.exec_module(s)
def vector(i):
    path=R/'go2-gs-corpus-v1'/spec(i)['motion']
    with np.load(path) as u:
        c=u['reference_s'];at=c-.020;groups=[];last=[]
        for key,t in [('imu','imu_available_s'),('joints','proprioception_available_s'),('contacts_n','proprioception_available_s')]:
            tm=u[t];v=u[key];g=s.features(tm,v,at);groups.append(g)
            ix=np.searchsorted(tm,at,side='right')-1;last.append([None if j<0 else float(tm[j]) for j in ix])
            for k in (0,1,53,149):np.testing.assert_array_equal(g[k],s.features(tm[tm<=at[k]],v[tm<=at[k]],at[k:k+1])[0])
    return np.column_stack(groups),last,at
def main():
    q=rd(D/'design.json')['train_q75'];xx=[];yy=[]
    for i in range(1,41):xx.append(vector(i)[0]);yy.append(orig(i)['ray'])
    mu,scale,w,b=s.regress(np.concatenate(xx),np.concatenate(yy));out={}
    for k in rd(D/'design.json')['jobs']:
        x,last,at=vector(int(k));pred=np.maximum(0,np.expm1((x-mu)/scale@w+b));out[k]=dict(ms=np.where(pred>=q,8,20).tolist(),pred=pred.tolist(),cutoff=at.tolist(),latest=last)
    dump(D/'choices.json',out)
if __name__=='__main__':main()
