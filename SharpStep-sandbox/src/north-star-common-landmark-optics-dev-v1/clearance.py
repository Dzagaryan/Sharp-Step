"""Secondary geometry bound with each archived foot center, without modifying placement."""
import numpy as np
from scipy.spatial.transform import Rotation
from placement import H,D,PHYS,read,write,sat_gaps
P=read(H/'placements.json')
out={}
for s in D['clips']:
    c=P[s['family']]['chosen'];center=np.array(c['center']);basis=np.column_stack([c[k] for k in ('right','up','normal')]);half=np.array([.12,.08,.001])
    with np.load(PHYS/'physical'/s['clip_id']/'physics/trajectory.npz') as z:
        pos=z['camera_position_m'][0];rot=Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]).as_matrix()
        feet=z['foot_position_b_m'][0]
        body=pos-np.einsum('nij,j->ni',rot,D['camera_offset_m'])
        world_feet=body[:,None]+np.einsum('nij,nkj->nki',rot,feet)
        loc=(world_feet-center)@basis
        foot_gap=np.linalg.norm(np.maximum(np.abs(loc)-half,0),axis=-1)
        lo=np.minimum([-.39,-.25,-.46],feet.min(axis=1)-.02);hi=np.maximum([.39,.25,.16],feet.max(axis=1)+.02)
        # SAT allows a time-dependent body radius. Evaluate the fixed global union for conservatism.
        L=lo.min(axis=0);U=hi.max(axis=0);origin=body+np.einsum('nij,j->ni',rot,(U+L)/2)
        gaps=sat_gaps(center,basis,half,origin,rot,(U-L)/2)
        out[s['clip_id']]=dict(min_foot_center_m=float(foot_gap.min()),min_foot_surface_for_20mm_radius_m=float(foot_gap.min()-.02),
             enlarged_body_box_min=L.tolist(),enlarged_body_box_max=U.tolist(),min_enlarged_box_separating_gap_m=float(gaps.min()),
             nonseparated_ticks=int((gaps<=0).sum()),t_s=float(z['time_s'][gaps.argmin()]))
write(H/'clearance.json',out)
