"""Descriptive actual CCD displacement of fixed world points over the 7.5 ms interval."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
H=Path(__file__).resolve().parent;N=H.parent/'north-star-wide-adc-phase-live-dev-v1';P=H.parent/'north-star-wide-adc-servo-optics-v1'
def read(x):return json.loads(x.read_text())
def displacement(root):
    results={}
    for file in sorted((root/'records').glob('*7.json')):
        record=read(file);rid,kind,arm=record['route'],record['kind'],record['arm']
        zero=read(file.with_name(file.name[:-6]+'0.json'))
        c=np.asarray(record['input_centers_s']);common=(np.arange(72)+.5)/30
        old=read(P/'pairs'/f'{rid}-S8-C8.json')['windows']
        with np.load(N/'cases'/file.stem/'physics/trajectory.npz') as ph:
            t=ph['time_s'];xyz=ph['camera_position_m'][0];rot=Slerp(t,Rotation.from_quat(ph['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
        def project(points,ts):
            p=np.stack([np.interp(ts,t,v) for v in xyz.T],axis=1);r=rot(ts).as_matrix();eye=np.einsum('tnp,tpk->tnk',points[None]-p[:,None],r);ray=eye/np.linalg.norm(eye,axis=2,keepdims=True)
            return np.array([191.5,107.5])-220.8*eye[...,1:]/eye[...,:1],ray
        windows=[]
        for i,w in enumerate(old):
            mask=np.logical_and.reduce([r['clocks'][cl]['windows'][i]['sharp'] for r in [zero,record] for cl in ['common','own']])
            world=np.array(w['world_xyz'],dtype=float).reshape(-1,3)[mask];j=w['first'];sl=slice(j,j+12)
            xy,a=project(world,c[sl]);uv,b=project(world,common[sl])
            dist=.625*np.linalg.norm(xy-uv,axis=2)
            degrees=np.degrees(np.arccos(np.clip((a*b).sum(axis=2),-1,1)))
            windows.append(dict(first=j,n=int(mask.sum()),first_xy_mean_px192=float(np.mean(dist[0])) if mask.any() else None,
                endpoint_xy_mean_px192=float(np.mean(dist[-1])) if mask.any() else None,all_xy_mean_px192=float(dist.mean()) if mask.any() else None,
                all_true_3d_bearing_deg=float(degrees.mean()) if mask.any() else None))
        results[file.stem]=windows
    return results
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--out',type=Path,default=H);a=arg.parse_args()
    (a.out/'geometry-displacement.json').write_text(json.dumps(displacement(a.out),indent=2,allow_nan=False)+'\n')
