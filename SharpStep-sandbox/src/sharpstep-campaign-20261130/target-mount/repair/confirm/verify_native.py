from pathlib import Path
import numpy as np,json,hashlib
D=Path(__file__).resolve().parent
load=lambda p:json.loads(p.read_text())
des=load(D/'design.json');rows=[];hashes=[];arrival=[]
for sp in des['clips']:
    d=D/'physical'/sp['clip_id'];events=load(d/'wire.json')['events'];by={v['kind']:v for v in events}
    assert sorted(by)==['issued','motor','observer'];meta=load(d/'physics/metadata.json')
    assert all(v['packet']==sp['packet'] for v in events)
    assert all(hashlib.sha256(bytes.fromhex(v['hex'])).hexdigest()==v['sha256'] for v in events)
    assert len({v['sha256'] for v in events})==1;arrival.append((sp['packet']['apply_sim_s']-by['observer']['sim_s'])*1000)
    with np.load(d/'physics/trajectory.npz') as z:
        assert np.allclose(np.diff(z['time_s']),.005) and np.isfinite(z['imu']).all() and np.isfinite(z['camera_position_m']).all()
        assert 'command' in z.files and z['command'].shape[0]==1
        use=(z['time_s']>=sp['packet']['apply_sim_s']+.02000001)&(z['time_s']<sp['packet']['end_sim_s']-.0200001)
        assert np.abs(z['command'][0,use,2]-sp['packet']['yaw_rad_s']).max()<1e-5
    for p in (d/'wire.json',d/'frames.json',d/'physics/trajectory.npz'):hashes.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(D)))
key=des['repeat'];a=D/'physical'/key;b=D/'repeat'/key
with np.load(a/'physics/trajectory.npz') as x,np.load(b/'physics/trajectory.npz') as y:
    repeat=max(float(np.max(np.abs(x[k]-y[k]))) for k in ('camera_position_m','camera_orientation_wxyz','imu','command'))
    assert repeat<1e-5
(D/'sources.sha256').write_text('\n'.join(hashes)+'\n')
(D/'verification.json').write_text(json.dumps(dict(families=len(des['families']),routes=len(des['clips']),min_notice_ms=min(arrival),max_notice_ms=max(arrival),repeat_absmax=repeat),indent=2)+'\n')
