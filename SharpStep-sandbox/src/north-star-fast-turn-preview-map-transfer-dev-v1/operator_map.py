"""Compact causal geometry estimates and a shared fixed eight-tap inverse."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
GY,GX=np.mgrid[0:217:8,0:385:8]
Y,X=np.indices((216,384),dtype='f4')
EXPAND=cv2.convertMaps(X/8,Y/8,cv2.CV_16SC2)
GRID=np.stack([np.ones_like(GX),(191.5-GX)/276,(107.5-GY)/276],axis=2)*1.5
QUERIES=np.array([-.240,-.160,-.120,-.080,-.040,-.020,0.,.010])
NODES=np.array([-.010,-.005,0.,.005,.010])
def forecast(sensor,c,lock,weights,receipt):
    base=sensor.predict(c,lock,'S_joint').copy()
    assert sensor.last_valid
    if receipt is None or receipt['sim_s']>lock+1e-12:return base
    cmd=receipt['packet']
    est=sensor.channels['imu'].get(lock,[0])[0][0,2]
    active=(c+QUERIES>=cmd['apply_sim_s']-1e-12)&(c+QUERIES<cmd['end_sim_s']-1e-12)
    innovation=active*(float(cmd['yaw_rad_s'])-float(est))
    return base+((innovation/weights['scale'])@weights['weights']).reshape(5,6)
def subposes(nodes,delta):
    return np.stack([np.interp(delta,NODES,col) for col in nodes.T],axis=1)
def prepare(path):
    assert path.shape==(48,6)
    rot=Rotation.from_rotvec(path[:,3:]).as_matrix()
    v=np.einsum('thwi,tij->thwj',GRID[None]-path[:,None,None,:3],rot)
    u=191.5-276*v[...,1]/v[...,0]-GX
    w=107.5-276*v[...,2]/v[...,0]-GY
    taps=np.stack([u,w],axis=-1).reshape(8,6,*GX.shape,2).mean(axis=1).astype('f4')
    fields=[]
    for tap in taps:
        full=cv2.remap(tap,*EXPAND,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        fields.append(cv2.convertMaps(X-full[...,0],Y-full[...,1],cv2.CV_16SC2))
    return fields
def apply(filtered,maps):
    acc=np.zeros(filtered.shape,dtype='u2')
    for uv in maps:acc+=cv2.remap(filtered,*uv,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
    residual=np.clip(filtered.astype('f4')-acc.astype('f4')/8,-12.,12.)
    return np.clip(np.rint(filtered.astype('f4')+residual),0,255).astype('u1')
def check():
    rng=np.random.default_rng(2718);x=rng.integers(0,256,(216,384,3),'u1')
    p=np.zeros((48,6));np.testing.assert_array_equal(apply(x,prepare(p)),x)
    ramp=np.broadcast_to(((np.arange(384)%32)*4+20)[None,:,None],x.shape).copy().astype('u1')
    p[:,1]=1.5/276
    corrected=apply(ramp,prepare(p));np.testing.assert_array_equal(corrected[10:100,5:25].astype(int)-ramp[10:100,5:25],4)
