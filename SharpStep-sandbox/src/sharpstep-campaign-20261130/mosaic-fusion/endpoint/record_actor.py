"""Recapture full actor observations from identical native rollouts; verify the motor and camera paths."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,json,sys,subprocess
import numpy as np
D=Path(__file__).resolve().parent
SRC=D.parent/'confirm'
ROOT=D.parents[3]
sys.path.insert(0,str(ROOT/'control_gs'))
import motions
IDS=[f'{i:04d}' for i in range(1,46,4)]
def one(key):
    out=D/'actors'/(key+'.npz')
    if out.exists():return
    prefix=SRC/'prefix-recorders'/(key+'.py')
    src=prefix if prefix.exists() else motions.CORPUS/'motion/provenance/record_corpus.py'
    s=src.read_text()
    changes=[('    env.scene.update = sample','    actor_rows, actor_expected = [], []\n    env.scene.update = sample'),
    ('            obs, _, term, trunc, _ = env.step(actor(obs["policy"]))','            raw_action=actor(obs["policy"])\n            if tick >= warm-decimation:\n                actor_rows.append(obs["policy"][0].clone())\n                actor_expected.append(raw_action[0].clone())\n            obs, _, term, trunc, _ = env.step(raw_action)'),
    ('    np.savez_compressed(out / "trajectory.npz", **series)','    np.savez_compressed(out / "actor.npz", time=timestamp(iss), obs=torch.stack(actor_rows).numpy(), actions=torch.stack(actor_expected).numpy(), joint=joint[0], order=np.array(joint_order), offset=action_term._offset[0].numpy(), scale=np.asarray(action_term._scale).reshape(-1))\n    np.savez_compressed(out / "trajectory.npz", **series)')]
    for a,b in changes:assert s.count(a)==1;s=s.replace(a,b)
    gen=D/'instruments'/(key+'.py');gen.parent.mkdir(exist_ok=True);gen.write_text(s)
    src=motions.run_isaac(SRC/'design.json',key,Path('/tmp/sharpstep-mosaic-endpoint')/key,motions.ISAAC,gen)
    with np.load(src/'actor.npz') as a,np.load(SRC/'motion'/(key+'.npz')) as b,np.load(src/'trajectory.npz') as phys:
        np.testing.assert_array_equal(a['joint'],b['joint_target_issued_rad'])
        np.testing.assert_allclose(a['obs'][:,9:12],b['body_command_m_s_rad_s'],rtol=0,atol=1e-6)
        np.testing.assert_allclose((a['actions']*a['scale']+a['offset'])[:,a['order']],a['joint'],rtol=0,atol=1e-6)
        np.testing.assert_array_equal(phys['camera_position_m'].reshape(-1,3),b['camera_position_m'].reshape(-1,3))
        np.testing.assert_array_equal(phys['camera_orientation_wxyz'].reshape(-1,4),b['camera_orientation_wxyz'].reshape(-1,4))
        out.parent.mkdir(exist_ok=True);np.savez_compressed(out,**{k:a[k] for k in a})
    print(key,flush=True)
def lane(i):
    for k in IDS[i::3]:
        subprocess.run(['taskset','-c',f'{24+2*i},{25+2*i}',sys.executable,str(D/'record_actor.py'),k],check=True)
if __name__=='__main__':
    if len(sys.argv)>1:one(sys.argv[1])
    else:
        with ThreadPoolExecutor(3) as pool:list(pool.map(lane,range(3)))
