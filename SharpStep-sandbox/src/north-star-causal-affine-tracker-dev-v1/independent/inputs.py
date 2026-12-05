"""Independently reconstruct source arrays and the fixed common world landmarks, read-only."""
from pathlib import Path
import hashlib,json
import cv2,numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent;RUNS=HERE.parent.parent
B=RUNS/'north-star-common-landmark-optics-dev-v1';P=RUNS/'north-star-fast-turn-preview-physics-dev-v1'
def rd(path):return json.loads(path.read_text())
def fp(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def inputs(clip):
    family='-'.join(clip.split('-')[:2]);branch=clip.split('-')[-1]
    source=rd(B/'results.json')['families'][family];old=source['routes'][branch]
    world=[p['xyz_m'] for p in source['points']];tags=np.array([p['surface_id'] for p in source['points']]);grid=np.array(world)
    with np.load(P/'physical'/clip/'shutter-poses.npz') as q:
        c=q['center_s'][48:60];pos=q['center_position'][48:60];rot=Rotation.from_quat(q['center_orientation'][48:60][:,[1,2,3,0]]).as_matrix()
    bank=B/'images'/clip;firstids=np.load(bank/'id.npy',mmap_mode='r');depth=np.load(bank/'depth.npy',mmap_mode='r')
    uv=[]
    for i,(p,r) in enumerate(zip(pos,rot)):
        xx=(grid-p)@r;px=np.array([191.5,107.5])-276*xx[:,1:]/xx[:,:1]
        ix,jy=px.round().astype(int).T;z=xx[:,0]
        assert np.all((ix>=8)&(ix<376)&(jy>=8)&(jy<208)&(z>.10))
        assert np.all(firstids[i,jy,ix]==tags)
        assert np.all(abs(z-depth[i,jy,ix])<=.035+.03*z)
        uv.append(px)
    keeps=np.array([p['pixel_keep'] for p in source['points']])
    assert np.max(np.abs(keeps-uv[0]))<1e-10
    frames=rd(P/'physical'/clip/'frames.json')['frames'][48:60]
    fixed=tuple([8]*12);ss=tuple(f['ms_S'] for f in frames);pp=tuple(f['ms_P'] for f in frames)
    assert ss==tuple(old['exposure_S']) and pp==tuple(old['exposure_P'])
    chans={m:np.load(bank/f'photon{m}.npy',mmap_mode='r') for m in (2,8)}
    signals={n:[chans[ms][i] for i,ms in enumerate(schedule)] for n,schedule in [('F8',fixed),('S',ss),('P',pp)]}
    signals['sharp']=np.load(bank/'sharp.npy',mmap_mode='r')
    return np.asarray(uv,dtype='f4'),tags,signals,c,dict(F8=fixed,S=ss,P=pp)
def describe():
    by={}
    for spec in rd(P/'design.json')['clips']:
        name=spec['clip_id'];uv,tags,signals,c,sched=inputs(name)
        by[name]=dict(eligible=len(tags),panel=int(np.sum(tags==7)),other=int(np.sum(tags!=7)),
             center_s=c.tolist(),source={n:dict(ms=list(s),sequence_sha=fp(np.stack(signals[n])),frame_hashes=[fp(x) for x in signals[n]]) for n,s in sched.items()})
    assert sum(q['eligible'] for q in by.values())==243 and sum(q['panel'] for q in by.values())==234
    return by
if __name__=='__main__':
    (HERE/'inputs.json').write_text(json.dumps(describe(),indent=1,sort_keys=True)+'\n')
