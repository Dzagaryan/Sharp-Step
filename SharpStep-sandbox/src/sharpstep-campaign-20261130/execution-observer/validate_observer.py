from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(HERE))
from bank import payload,OFFSETS
from observer import independent_inputs


def pack(file):
    with np.load(file) as a:
        t = a['time_s']
        def stream(measured,received,v):
            return dict(measured_s=measured,received_s=received,values=v)
        return dict(imu=stream(t,t,a['imu'][0]),joints=stream(t[::4],t[::4]+.02,a['joints'][0,::4]),
                    feet=stream(t[::2],t[::2]+.005,a['contacts_n'][0,::2]),
                    motor_echo=stream(a['joint_target_issued_s'],a['joint_target_available_s']+.02,a['joint_target_issued_rad'][0]))


def verify(stage):
    prev = stage=='previous'
    root = BASE/'twist-transfer' if prev else HERE/'confirm'
    spec = json.loads((root/'design.json').read_text())['families']
    models = joblib.load(HERE/'models.joblib')
    source = HERE/'sharpstep-execution-observer.tar.gz'
    with tempfile.TemporaryDirectory() as loc:
        dst = Path(loc)
        with tarfile.open(source) as arc:
            arc.extractall(dst,filter='data')
        jobs = []
        if prev:
            a = dict(np.load(HERE/'test.npz'))
            forecasts = dict(np.load(HERE/'test-forecasts.npz'))
        for i,g in enumerate(spec):
            key = g['family']
            branches = ('cancel','mixed') if prev else ('cancel','mixed','delayed','half')
            if prev:
                probabilities = {kind:np.stack([forecasts[f'{off}_{kind}_p'][i] for off in OFFSETS]) for kind in ('sensors','targets')}
                anchor,response = a['anchor'][i],a['response'][i]
                poses = {kind:np.stack([forecasts[f'{off}_{kind}_probability'][i] for off in OFFSETS]) for kind in probabilities}
            else:
                obs = dict(np.load(root/'observations/nominal'/f'{key}.npz'))
                anchor,response = obs['anchor'][0],obs['response'][0]
                probabilities = {}
                for kind in ('sensors','targets'):
                    parts = []
                    for left in (0,2):
                        v = dict(past=obs['past'],observation=obs['observation'][:,left:left+2],delta=obs['delta'][None])
                        parts.append(np.stack([models[f'{off}/{kind}'][0].predict(*independent_inputs(v,j,kind))[0] for j,off in enumerate(OFFSETS)]))
                    probabilities[kind] = np.concatenate(parts,axis=1)
                poses = {kind:anchor+val[...,None]*response for kind,val in probabilities.items()}
            for b,branch in enumerate(branches):
                name = key+'-'+branch
                p,target,received = payload(root/'physical',name)
                packet = dict(issued_s=p['issued_sim_s'],received_s=received,apply_s=g['apply'],end_s=p['end_sim_s'],twist=target.tolist())
                s = pack(root/'physical'/name/'physics/trajectory.npz')
                arrays = {k+'_'+col:x for k,entry in s.items() for col,x in entry.items()}
                arrays.update({pref+kind:v[:,b] for group,pref in ((probabilities,'p_'),(poses,'pose_')) for kind,v in group.items()})
                idx = len(jobs)
                np.savez(dst/f'{idx}.npz',**arrays,anchor=anchor,applied=anchor.astype('f8')+response)
                jobs.append(dict(i=idx,packet=packet,old=g['baseline']))
        (dst/'jobs.json').write_text(json.dumps(jobs))
        subprocess.run([sys.executable,'-I',str(HERE/'isolated_observer.py'),str(dst)],check=True,cwd=dst)
        report = json.loads((dst/'checks.json').read_text())
    report.update(families=len(spec),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),stage=stage)
    (HERE/f'portable-{stage}.json').write_text(json.dumps(report,indent=1)+'\n')


if __name__=='__main__':
    if sys.argv[1] not in ('previous','fresh'):
        raise ValueError('expected previous or fresh')
    verify(sys.argv[1])
