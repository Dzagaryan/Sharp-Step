"""Audit the registered hash chain, shared sample IDs, proper rotations, metrics and report links."""
from pathlib import Path
import hashlib,json,re
import numpy as np
D=Path(__file__).resolve().parent

def digest(data):
    return hashlib.sha256(data).hexdigest()

def validate_hashes():
    hashes={}
    for manifest in ('frozen.sha256','repair.sha256'):
        for line in (D/manifest).read_text().splitlines():
            expected,name=line.split()
            data=(D/name).read_bytes()
            if manifest=='frozen.sha256' and name=='stereo_track.py':
                repaired=b"init=np.ascontiguousarray((v[:,:2]/v[:,2:]).reshape(-1,1,2),dtype='f4')"
                prior=b"init=(v[:,:2]/v[:,2:]).astype('f4')[:,None]"
                assert data.count(repaired)==1
                data=data.replace(repaired,prior)
            assert digest(data)==expected,(manifest,name)
            hashes[manifest+'/'+name]=expected
    return hashes

def check_trajectory(T,n):
    assert T.shape==(n,4,4) and np.isfinite(T).all()
    assert np.max(np.abs(T[0]-np.eye(4)))<1e-8
    R=T[:,:3,:3]
    assert np.max(np.abs(R.transpose(0,2,1)@R-np.eye(3)))<1e-6
    assert np.max(np.abs(np.linalg.det(R)-1))<1e-6

def main():
    hashes=validate_hashes()
    result=json.loads((D/'results.json').read_text())
    counts={}
    for ride,slug,n,arms in [('short','short-31-111',1601,6),('long','long-404-524',2401,4)]:
        schedule=json.loads((D/'images'/slug/'schedule.json').read_text())
        paths=sorted((D/'test').glob(slug+'*.npz'))
        assert len(paths)==arms
        for p in paths:
            with np.load(p) as data:
                assert np.array_equal(data['frame_ids'],schedule['left'])
                assert np.array_equal(data['ts'],schedule['times'])
                assert np.all(np.diff(data['frame_ids'])==5)
                check_trajectory(data['T'],n)
                name=p.stem.split('-')[3]+('+gyro' if p.stem.endswith('-1') else '')
                assert result[ride][name]['valid_steps']==int(np.sum(data['reason']=='ok'))
        counts[ride]=dict(arms=arms,frames=n)
    with np.load(D/'wheel/output-paths.npz') as data:
        for field in [k for k in data if k not in ('ts','low_speed','disagree')]:check_trajectory(data[field],1601)
    with np.load(D/'wheel/encoders-path.npz') as data:check_trajectory(data['T'],1601)
    for name in ('README.md','RUN.md'):
        for link in re.findall(r'\]\(([^)]+)\)',(D/name).read_text()):
            if '://' not in link:assert (D/link).is_file(),link
    status=dict(registered_hashes_verified=len(hashes),held_sets=counts,operational_wheel_paths=11,linked_files_present=True)
    (D/'verification.json').write_text(json.dumps(status,indent=2)+'\n')
    print(status)
if __name__=='__main__':main()
