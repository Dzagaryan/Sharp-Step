from pathlib import Path
import hashlib
import json
import os
import pickle
import shutil
import sys
import tarfile
import tempfile
import time
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import forecast as ref
import second_imu as si
from signals import grand,G

def main():
    os.sched_setaffinity(0,{18})
    with (HERE/'weights.pkl').open('rb') as f:weights=pickle.load(f)
    archive=HERE/'sharpstep-anymal-forecast.tar.gz'
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)
        with tarfile.open(archive) as stream:
            for info in stream:
                path=Path(info.name)
                if path.is_absolute() or '..' in path.parts or path.parts[0]!='anymal_forecast' or not info.isfile():raise ValueError(path)
                output=dest/path;output.parent.mkdir(exist_ok=True);output.write_bytes(stream.extractfile(info).read())
        sys.path.insert(0,temp)
        from anymal_forecast import Forecast,Observation,project_body_velocity
        assert Path(sys.modules['anymal_forecast'].__file__).is_relative_to(dest)
        models={tag:Forecast(tag) for tag in ('short','full')}
        diff={tag:{k:0. for k in ('current','sensor','constant')} for tag in models}
        times=[];points=0;poisons=0;reordered=0
        for name in ref.DES['grandtour']['holdout']:
            with np.load(HERE/'derived'/(name+'.npz')) as file:prepared=dict(file)
            sig=grand(name);root=si.C/'grandtour-exposure'/name
            ca,cam=si.read_tar(root,'hdr_front',['timestamp']);sf,stream=si.read_tar(root,'stim320_imu',['timestamp','ang_vel','lin_acc'])
            ori=Rotation.from_matrix(si.OPT_FROM_FLU.T@G(ca['transform'])[:3,:3]@G(sf['transform'])[:3,:3].T)
            st=np.c_[ori.apply(stream['ang_vel']),ori.apply(stream['lin_acc'])];st_t=stream['timestamp']-cam['timestamp'][0]
            speed=project_body_velocity(sig['v'],sig['w'],sig['lever'],sig['basefromcam'].as_matrix())
            arrays=((sig['it'],sig['iv']),(sig['st'],sig['prop']),(sig['st'],speed),(st_t,st),(sig['ct'],sig['cmd']))
            indices=np.unique(np.r_[np.linspace(0,len(prepared['t'])-1,8,dtype=int),np.flatnonzero((abs(prepared['cmd'][:,-1]-prepared['cmd'][:,0])>=.1).any(1))[:3]])
            for idx in indices:
                origin=prepared['t'][idx];inputs=[];corrupted=[];reverse=[]
                for clock,vals in arrays:
                    bounds=np.searchsorted(clock,[origin-.60,origin+.05]);tt=clock[bounds[0]:bounds[1]].copy();v=vals[bounds[0]:bounds[1]].copy()
                    inputs.append(Observation(tt,tt,v))
                    spoiled=v.copy();spoiled[tt>origin-.005]=np.nan
                    corrupted.append(Observation(tt,tt,spoiled))
                    reverse.append(Observation(tt[::-1],tt[::-1],v[::-1]))
                p={k:prepared[k][idx:idx+1] for k in ['prop','speed','cmd','imu_w','old']}
                for tag,model in models.items():
                    key='30_prefix' if tag=='short' else 'all_prefix'
                    tic=time.perf_counter_ns();pred,kind=model.predict(origin,*inputs);times.append((time.perf_counter_ns()-tic)/1.e6)
                    assert kind=='current'
                    order,mode=model.predict(origin,*reverse);np.testing.assert_array_equal(order,pred);reordered+=1
                    poison,mode=model.predict(origin,*corrupted);np.testing.assert_array_equal(poison,pred);poisons+=1
                    for arm in ('current','sensor','constant'):
                        expected=ref.predict(p,'physics' if arm=='constant' else arm,True,None if arm=='constant' else weights[key][arm]['fixed'])[0]
                        if arm=='constant':
                            current,k=model.predict(origin,*inputs[:-1],None)
                        elif arm=='sensor':
                            current,k=model.history(p['prop'][0],p['speed'][0],p['old'][0],None)
                        else:
                            current,k=pred,kind
                        assert k==arm
                        diff[tag][arm]=max(diff[tag][arm],float(np.max(abs(current-expected))))
                points+=1
        assert max(v for d in diff.values() for v in d.values())<2e-6,diff
        si.write(HERE/'portable-results.json',dict(archive=hashlib.sha256(archive.read_bytes()).hexdigest(),missions=14,
            actual_source_decisions=points,candidate_models=2,max_abs_m_or_rad=diff,future_corruption_identical=poisons,
            reversed_input_order_identical=reordered,p50_p95_p99_ms=np.percentile(times,[50,95,99]).tolist(),cpus=[18]))
if __name__=='__main__':main()
