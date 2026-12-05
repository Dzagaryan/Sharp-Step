"""The temporal and spatial motion-field representation accepted by the author test."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
RGB=HERE.parent/'rgb-confirm'
H,W=216,384
K=np.array([[276.,0.,191.5],[0.,276.,107.5],[0.,0.,1.]])
Y,X=np.mgrid[0:H:2,0:W:2]
GRID=np.stack((X,Y,np.ones_like(X)),axis=-1).astype('f8')
FREQ={'nominal':(20,.020),'fast':(1,.002)}

def rotation(angles):
    x,y,z=-np.asarray(angles)
    cx,cy,cz=np.cos([x,y,z]);sx,sy,sz=np.sin([x,y,z])
    rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    rz=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    return rx@ry@rz

def motion_field(times,rates):
    """Match author 10 -> 8 segments, preserving the two exact Euler-product orders."""
    assert times.shape==(11,) and rates.shape==(11,3)
    step=[]
    for i in range(10):
        phase=i%5
        if phase==4:continue
        w=rates[i]+.25*phase*(rates[i+1]-rates[i])
        step.append(rotation(w*(times[i+1]-times[i])*1.25))
    right=[];acc=np.eye(3)
    for r in step[4:]:
        acc=r@acc;right.append(acc)
    left=[];acc=np.eye(3)
    for r in step[3::-1]:
        acc=acc@r;left.append(np.linalg.inv(acc))
    rotations=list(reversed(left))+[np.eye(3)]+right
    points=[]
    for orient in rotations:
        hom=K@orient@np.linalg.inv(K)
        x=GRID@hom.T
        points.append(x[:,:,:2]/x[:,:,2:])
    return np.diff(points,axis=0).transpose(1,2,0,3).reshape(H//2,W//2,16).astype('f4')

class Route:
    def __init__(self,clip):
        with np.load(RGB/'motion'/f'{clip}.npz') as z:
            self.ts=z['time_s'].copy()
            self.omega=z['imu'][:,:3][:,[1,2,0]]*np.array([-1.,-1.,1.])
            self.centers=z['reference_s'].copy()
    def nodes(self,i,profile):
        stride,delay=FREQ[profile]
        times=self.ts[::stride];rates=self.omega[::stride]
        center=float(self.centers[i]);close=center+.01
        n=int(np.searchsorted(times+delay,close+1e-10,side='right'))
        if n==0:raise ValueError('No arrived source measurements')
        latest=times[n-1]
        assert latest+delay<=close+1e-9
        nodes=np.linspace(center-.01,close,11)
        values=np.stack([np.interp(nodes,times[:n],rates[:n,k]) for k in range(3)],axis=1)
        source_mask=(times[:n]>=nodes[0]-1e-9)&(times[:n]<=close+1e-9)
        return nodes,values,dict(frame_id=int(i),center_s=center,cutoff_s=close,arrived_count=n,
                 latest_measurement_s=float(latest),latest_arrival_s=float(latest+delay),
                 arrived_measured_in_exposure=int(source_mask.sum()),distinct_node_rates=len(np.unique(values,axis=0)))
    def guide(self,i,profile):
        nodes,rates,rec=self.nodes(i,profile)
        return motion_field(nodes,rates),rec

def images(clip):
    affected=json.loads((RGB/'clearance-repair/affected.json').read_text())
    src=RGB/'clearance-repair' if clip in affected else RGB
    with np.load(src/'frames'/f'{clip}.npz') as z:
        ids=json.loads((RGB/'design.json').read_text())['frame_ids']
        index={int(i):j for j,i in enumerate(z['frame_id'])}
        select=[index[i] for i in ids]
        return ids,z['raw'][select],z['raw_noisy'][select],z['sharp'][select]
