"""Analytic geometry and cutoff tests, independent of the archive labels."""
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from gyro_projection import GyroProjection

K=np.array([[160.,0,120],[0,160.,80],[0,0,1]])
t=np.arange(61)*.002
xy=np.array([[120.,80.],[142.,51.],[100.,118.]])
D=np.array([-.06,.003,-.001,0])
omega=np.tile([0,.8,0],(len(t),1))
cut=.091
c0=.010
T=.110

def make(w=omega,fs=None,row=0,axes=np.eye(3),tt=t):
    return GyroProjection(tt,w,cut,axes,K,fs,row,80)

def verify():
    expected=xy.copy(); z=(xy[:,0]-120)/160
    angle=.8*(T-c0); cos,sin=np.cos(angle),np.sin(angle)
    expected[:,0]=120+160*(cos*z-sin)/(sin*z+cos)
    expected[:,1]=80+(xy[:,1]-80)/(sin*z+cos)
    flat=make().transport(xy,c0,T)
    assert np.max(np.abs(flat-expected))<1e-10
    zero=make(w=np.zeros_like(omega),fs=D,row=1e-4).transport(xy,c0,T)
    assert np.max(np.abs(zero-xy))<1e-9
    delayed=omega.copy();delayed[t>cut]=[1e6,-1e6,np.nan]
    p=make(fs=D,row=1e-4).transport(xy,c0,T)
    different=make(w=delayed,fs=D,row=1e-4).transport(xy,c0,T)
    assert np.array_equal(p,different)
    # Move rays analytically according to the row times of the computed target coordinates.
    ray2=cv2.fisheye.undistortPoints(xy[:,None],K,D)[:,0]
    ray=np.column_stack([ray2,np.ones(len(ray2))])
    dt=(T+(p[:,1]-80)*1e-4)-(c0+(xy[:,1]-80)*1e-4)
    out=Rotation.from_rotvec(-dt[:,None]*omega[:len(xy)]).apply(ray)
    q=cv2.fisheye.projectPoints(out[:,None],np.zeros(3),np.zeros(3),K,D)[0][:,0]
    assert np.max(np.abs(q-p))<1e-7
    rows=np.array([[0,0,1],[1,0,0],[0,1,0.]])
    assert np.max(np.abs(make(w=omega@rows,axes=rows,fs=D,row=1e-4).transport(xy,c0,T)-p))<1e-9
    try:
        make(tt=np.r_[t[:8],t[20:]],w=np.r_[omega[:8],omega[20:]])
    except ValueError:
        pass
    else:
        raise AssertionError("Gap failed to trigger abstention")
    return dict(pinhole_error_max=float(np.abs(flat-expected).max()),
                fisheye_rs_error_max=float(np.abs(p-q).max()),
                identity_error_max=float(np.abs(zero-xy).max()),
                future_packet_bitwise_invariant=True,sensor_axes_pass=True,gap_abstained=True)

if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
