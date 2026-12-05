from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
from bank import describe,payload,motion,OFFSETS
from inputs import observations,actual_commands
sys.path.insert(0,str(BASE/'twist-transfer'))
from go2_forecast import Predictor

BRANCHES = ('cancel','mixed','delayed','half')
COND = [('nominal',0,False),('lat5',5,False),('lat10',10,False),('noise',0,True),('lat5_noise',5,True),('lat10_noise',10,True)]


def run(job):
    spec,core = job
    os.sched_setaffinity(0,{core}); torch.set_num_threads(1)
    model = Predictor()
    for g in spec:
        key = g['family']
        inputs = [HERE/'physical'/(key+'-'+branch) for branch in BRANCHES]
        while any(not (p/'complete.json').is_file() for p in inputs):
            time.sleep(2)
        names = [p.name for p in inputs]
        packets = [payload(HERE/'physical',name) for name in names]
        assert all(p[0]==packets[0][0] and p[2]==packets[0][2] for p in packets)
        packet,target,receipt = packets[0]
        apply = g['apply']; cut = apply-.02
        assert receipt<=cut
        old = np.asarray(g['baseline'])
        p = dict(issued_s=packet['issued_sim_s'],received_s=receipt,apply_s=apply,end_s=packet['end_sim_s'],twist=target)
        archives,original,truth,readback = [],[],[],[]
        for input_dir,branch in zip(inputs,BRANCHES):
            path = input_dir/'physics/trajectory.npz'
            with np.load(path) as src:
                z = {k:src[k] for k in src}
            archives.append(z)
            hist,reference,_ = motion.samples(path,[cut]);truth.append(reference[0,2]);original.append(hist[0])
            actual = actual_commands(z,apply,old,target)
            expected = np.where(OFFSETS>=0,{'mixed':1.,'cancel':0.,'half':.5,'delayed':0.}[branch],0.)
            if branch=='delayed':
                expected[OFFSETS>=40] = 1.
            np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-6)
            with np.load(input_dir/'actor.npz') as act:
                use = np.searchsorted(z['body_command_policy_use_s'],act['t']-1e-8)
                np.testing.assert_allclose(act['cmd'],z['body_command_m_s_rad_s'][0,use],rtol=0,atol=1e-6)
                np.testing.assert_allclose(act['joints'],z['joint_target_issued_rad'][0,use],rtol=0,atol=1e-6)
            readback.append(actual)
        for h in original[1:]:
            np.testing.assert_array_equal(original[0],h)
        for branch in (1,2,3):
            use = archives[0]['time_s']<=apply+1e-8
            for channel in ('camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n'):
                np.testing.assert_array_equal(archives[0][channel][0,use],archives[branch][channel][0,use])
        for name,delay,noisy in COND:
            dst = HERE/'observations'/name/f'{key}.npz'
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True,exist_ok=True)
            bank = {k:[] for k in ('past','observation','anchor','response')}
            for i in range(4 if noisy else 1):
                seed = [g['seed'],i,88235] if noisy else None
                values = [observations(z,apply,old,delay,seed) for z in archives]
                common,update,hist = [np.stack(s) for s in zip(*values)]
                for b in (1,2,3):
                    np.testing.assert_array_equal(common[0],common[b])
                    np.testing.assert_array_equal(hist[0],hist[b])
                if name=='nominal':
                    np.testing.assert_array_equal(hist[0],original[0])
                    for b in (0,1):
                        oldc,oldu,_ = describe(inputs[b]/'physics/trajectory.npz',apply,old,target)
                        np.testing.assert_allclose(oldc,common[b],rtol=0,atol=1e-9)
                        np.testing.assert_array_equal(oldu,update[b])
                shared = OFFSETS<40
                np.testing.assert_array_equal(update[0,shared],update[2,shared])
                anchor = model.predict(hist[0],cut)[2]
                conditioned = model.predict(hist[0],cut,p)[2]
                for k,v in (('past',common[0]),('observation',update),('anchor',anchor),('response',conditioned-anchor)):
                    bank[k].append(v)
            tmp = dst.with_suffix('.tmp.npz')
            np.savez(tmp,**bank,truth=np.stack(truth),ack=np.stack(readback),delta=target-old,offsets=OFFSETS)
            tmp.replace(dst)
        print(key,flush=True)


if __name__ == '__main__':
    d = json.loads((HERE/'design.json').read_text())
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,[(d['families'][i::4],core) for i,core in enumerate((13,15,17,19))]))
