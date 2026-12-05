"""Select a static plane from geometry alone. This module reads no RGB or optical scores."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent;R=H.parent;BASE=R/'north-star-fast-turn-preview-optics-dev-v1'
sys.path.insert(0,str(BASE))
from imaging import geometry,PHYS,read,write
D=read(PHYS/'design.json');FRUSTA=read(BASE/'sibling-points/frusta.json')
WIDTH=.24;HEIGHT=.16;IDS=np.arange(48,60);F=276.;CX=191.5;CY=107.5
def norm(v):return v/np.linalg.norm(v)
def projected(points,p,r):
    x=(points-p)@r
    return np.column_stack((CX-F*x[:,1]/x[:,0],CY-F*x[:,2]/x[:,0])),x[:,0]
def sat_gaps(center,orientation,half,body_center,body_rot,body_half):
    """Positive normalized separating-axis gap is a lower bound on surface distance."""
    n=len(body_center);fixed=np.broadcast_to(orientation,(n,3,3))
    candidates=[fixed[:,:,j] for j in range(3)]+[body_rot[:,:,j] for j in range(3)]
    candidates.extend(np.cross(body_rot[:,:,i],fixed[:,:,j]) for i in range(3) for j in range(3))
    axes=np.stack(candidates,axis=1)
    lengths=np.linalg.norm(axes,axis=-1)
    axes/=np.where(lengths>1e-10,lengths,1.)[:,:,None]
    d=np.abs(np.einsum('nac,nc->na',axes,body_center-center))
    d-=np.abs(axes@orientation)@half
    d-=np.abs(axes@body_rot)@body_half
    d[lengths<1e-10]=-1e8
    return np.max(d,axis=1)
def side_corners(c,b):return np.array([c+b[:,0]*x+b[:,1]*y for x,y in itertools.product((-.12,.12),(-.08,.08))])
def run(family):
    scopes=[];cent=FRUSTA[family]['near_at_every_center']['world_center_m'];cent=np.asarray(cent)
    view=None
    for spec in (s for s in D['clips'] if s['family']==family):
        _,_,pp,rr,this=geometry(PHYS,spec)
        if view is None:view=this
        depths=np.load(BASE/'images'/spec['clip_id']/'depth.npy',mmap_mode='r')[IDS]
        with np.load(PHYS/'physical'/spec['clip_id']/'physics/trajectory.npz') as z:
            cp=z['camera_position_m'][0];body_rot=Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]).as_matrix()
            center=cp-np.einsum('nij,j->ni',body_rot,D['camera_offset_m'])
            feet=z['foot_position_b_m'][0] if 'foot_position_b_m' in z else None
            margins=[float(np.max(np.abs(feet[:,:,0]))),float(np.max(np.abs(feet[:,:,1]))),float(feet[:,:,2].min()),float(feet[:,:,2].max())] if feet is not None else None
        scopes.append(dict(name=spec['clip_id'],p=pp[IDS],r=rr[IDS],dep=depths,body=center+body_rot[:,:,2]*(-.15),
                      body_rot=body_rot,feet_body_limits=margins))
    direction=cent-np.mean(np.concatenate([s['p'] for s in scopes]),axis=0);direction[2]=0.;direction=norm(direction)
    up=np.array([0.,0.,1.]);right=norm(np.cross(direction,up));basis=np.column_stack((right,up,direction))
    half=np.array([WIDTH/2,HEIGHT/2,.001])
    grid=np.array(list(itertools.product(np.linspace(-.12,.12,13),np.linspace(-.08,.08,9))))
    shifts=sorted(itertools.product((-.06,0.,.06),repeat=3),key=lambda v:(sum(float(x*x) for x in v),v))
    details=[]
    for st in shifts:
        c=cent+basis@st
        corners=side_corners(c,basis);points=c+grid[:,:1]*right+grid[:,1:]*up
        all_visible=np.ones(len(points),bool);feasible=True;per={}
        for sc in scopes:
            visible=np.ones(len(points),bool)
            for p,r,dep in zip(sc['p'],sc['r'],sc['dep']):
                outer,z=projected(corners,p,r)
                feasible=feasible and bool(np.all((z>.1)&(z<=1)) and np.all((outer[:,0]>=8)&(outer[:,0]<376)&(outer[:,1]>=8)&(outer[:,1]<208)))
                uv,z=projected(points,p,r);ix,iy=np.rint(uv).astype(int).T
                inside=(ix>=0)&(iy>=0)&(ix<384)&(iy<216)
                visible &= inside&(z < dep[np.clip(iy,0,215),np.clip(ix,0,383)])
            all_visible &= visible
            gaps=sat_gaps(c,basis,half,sc['body'],sc['body_rot'],np.array([.39,.25,.31]))
            per[sc['name']]=dict(visible=int(visible.sum()),min_separation_m=float(gaps.min()),overlap_ticks=int(np.sum(gaps<=0)),worst_tick=int(gaps.argmin()),
                 measured_foot_centers_body_bounds=sc['feet_body_limits'])
        local=(corners-view.origin)@view.basis
        clearance=min((local-view.bounds[:3]).min(),(view.bounds[3:]-local).min())
        boxes=view.boxes
        bp=(boxes[:,:3]+boxes[:,3:])/2@view.basis.T+view.origin
        static_gap=[float(sat_gaps(c,basis,half,bp[j:j+1],view.basis[None],(b[3:]-b[:3])/2)[0]) for j,b in enumerate(boxes)]
        candidate=dict(offset=list(st),center=c.tolist(),right=right.tolist(),up=up.tolist(),normal=direction.tolist(),half_width_m=.12,half_height_m=.08,
           frustum=feasible,grid=117,all36_visible=int(all_visible.sum()),all36_fraction=float(all_visible.mean()),body_clear=all(q['min_separation_m']>0 for q in per.values()),
           room_boundary_gap_m=float(clearance),original_box_gap_m=static_gap,per_route=per)
        details.append(candidate)
        if feasible and candidate['all36_fraction']>=.8 and candidate['body_clear']:break
    priorit=[c for c in details if c['frustum'] and c['all36_fraction']>=.8]
    if priorit:chosen=next((c for c in priorit if c['body_clear']),priorit[0])
    else:chosen=max((c for c in details if c['frustum']),key=lambda a:a['all36_fraction'],default=None)
    return dict(source_center=cent.tolist(),chosen=chosen,candidates=details)
if __name__=='__main__':
    write(H/'placements.json',{k:run(k) for k in sorted(FRUSTA)})
