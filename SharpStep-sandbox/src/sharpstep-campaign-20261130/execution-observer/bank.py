from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE/'twist-forecast'))
import evaluate as motion

OFFSETS = np.asarray([-20,0,5,10,20,40,60])
FEATURES = ('imu','joints','feet','targets')
PARTS = dict(imu=6,joints=24,feet=4,targets=12)
NAMES = ('base','mixed')


def sample(times,ready,values,cutoffs):
    assert np.all(np.diff(times)>=0) and np.all(np.diff(ready)>=0)
    idx = np.searchsorted(ready,cutoffs+1e-8,'right')-1
    assert idx.min()>=0 and np.all(times[idx]<=cutoffs+1e-8)
    return values[idx].astype('f8')


def describe(path, apply, old, target):
    with np.load(path) as a:
        t = a['time_s']
        signals = {
            'imu':(t,t,a['imu'][0]),
            'joints':(t[::4],t[::4]+.02,a['joints'][0,::4]),
            'feet':(t[::2],t[::2]+.005,np.clip(a['contacts_n'][0,::2],0,200)),
            'targets':(a['joint_target_issued_s'],a['joint_target_available_s']+.020,a['joint_target_issued_rad'][0]),
        }
        later = []
        last_pre = apply-.005
        for key in FEATURES:
            ts,rx,v = signals[key]
            local = []
            for offset in OFFSETS:
                now = apply+offset*.001
                origin = min(last_pre,now)
                t0 = sample(ts,rx,v,np.array([origin]))[0]
                stack = sample(ts,rx,v,np.array([max(origin,now-.020),max(origin,now-.010),now]))
                local.append(stack-t0)
            later.append(np.stack(local))
        # The static summary for -20 and 0 must be taken at that decision time.
        common = []
        for offset in OFFSETS:
            anchor = apply+min(-5,offset)*.001
            state = []
            for key in FEATURES:
                ts,rx,v = signals[key]
                hist = sample(ts,rx,v,anchor+np.arange(-6,1)*.020)
                state.extend([hist[-1],hist[-1]-hist[-2],hist[-1]-hist[-4],hist.mean(0)])
            common.append(np.concatenate([*state,old]))
        act = sample(a['body_command_policy_use_s'],a['body_command_available_s'],a['body_command_m_s_rad_s'][0],apply+OFFSETS*.001)
        eq = np.max(np.abs(act-target),axis=-1)<1e-6
        negative = np.max(np.abs(act-old),axis=-1)<1e-6
        assert np.all(eq|negative)
    return np.stack(common),np.concatenate(later,axis=-1),eq.astype('f8')


def payload(root, name):
    s = json.loads((root/name/'wire.json').read_text())
    record = next(e for e in s['events'] if e['kind']=='observer')
    raw = bytes.fromhex(record['hex'])
    assert hashlib.sha256(raw).hexdigest()==record['sha256']
    body = json.loads(raw)
    return body,np.array([body[k] for k in ('forward_m_s','left_m_s','yaw_rad_s')]),float(record['sim_s'])


def bank(part):
    phase = BASE/('twist-forecast' if part=='source' else 'twist-transfer')
    spec = json.loads((phase/'design.json').read_text())
    groups = spec['families']
    pack = []
    if part=='source':
        arrays = {}
        for subset in ('dev','test'):
            with np.load(phase/(subset+'-predictions.npz')) as ar:
                subgroup = [g for g in groups if g['split']==subset]
                for i,g in enumerate(subgroup):
                    arrays[g['family']] = (ar['state'][i,0,2],ar['truth'][i,[0,7],2],ar['sensor_history'][i])
    else:
        with np.load(phase/'predictions.npz') as ar:
            arrays = {g['family']:(ar['state'][i,0,2],ar['truth'][i,[8,7],2],ar['sensor_history'][i]) for i,g in enumerate(groups)}
    with np.load(BASE/'twist-transfer/response.npz') as ar:
        w = {k:ar[k] for k in ar}
    for g in groups:
        key = g['family']
        old = np.asarray(g['baseline'])
        p,target,receipt = payload(phase/'physical',key+'-mixed')
        apply = g['apply']
        assert receipt<=apply-.02 and p['apply_sim_s']==apply
        cancel = 'base' if part=='source' else 'cancel'
        if part!='source':
            p2,_,_ = payload(phase/'physical',key+'-cancel')
            assert p==p2
        data = [describe(phase/'physical'/(key+'-'+tag)/'physics/trajectory.npz',apply,old,target) for tag in (cancel,'mixed')]
        c,o,ack = [np.stack(s) for s in zip(*data)]
        np.testing.assert_array_equal(c[0],c[1])
        np.testing.assert_array_equal(o[0,0],o[1,0])
        anchor,truth,history = arrays[key]
        z = (motion.state_descriptor(history[None])[0]-w['zm'])/w['zs']
        slopes = w['bm']+np.tensordot(z,w['bw'],axes=(0,0))
        delta = target-old
        response = delta@slopes[:,2,:]
        pack.append((c[0],o,ack,delta,anchor,response,truth))
    keys = ('past','observation','ack','delta','anchor','response','truth')
    root = HERE/(part+'.npz')
    np.savez(root,**{k:np.stack(a) for k,a in zip(keys,zip(*pack))},families=[g['family'] for g in groups],offsets=OFFSETS)
    return root


if __name__ == '__main__':
    phase = sys.argv[1]
    if phase=='test':
        while not (HERE/'frozen.json').is_file():
            time.sleep(2)
    print(bank(phase),flush=True)
