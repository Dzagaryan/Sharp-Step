import ctypes
from pathlib import Path
import sys
import cv2,numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent/'north-star-fast-turn-preview-map-transfer-dev-v1'))
from operator_map import GX,GY,EXPAND,X,Y,prepare
lib=ctypes.CDLL(str(D/'depth.so'))
for name,n in [('visibility',7),('maps',6)]:
    f=getattr(lib,name);f.argtypes=[ctypes.c_void_p]*n;f.restype=None
def ptr(*arr):
    assert all(x.flags.c_contiguous for x in arr)
    return tuple(x.ctypes.data for x in arr)
def rt(path):return np.ascontiguousarray(Rotation.from_rotvec(path[:,3:]).as_matrix()),np.ascontiguousarray(path[:,:3])
def visible(depth,ids,rot,pos,view,out):
    lib.visibility(*ptr(depth,ids,rot,pos,view.depth,view.ids,out))
def dense(depth,path,mask):
    assert depth.shape==(216,384) and depth.dtype==np.float32 and mask.dtype==np.uint8
    rot,pos=rt(path);out=np.empty((2,8,216,384,2),'f4')
    lib.maps(*ptr(depth,rot,pos,mask,out[0],out[1]))
    return [[cv2.convertMaps(im,None,cv2.CV_16SC2) for im in vals] for vals in out]
def plane(path,z):
    rot,pos=rt(path);points=np.stack((np.ones_like(GX),(191.5-GX)/276,(107.5-GY)/276),axis=-1)*z
    local=np.einsum('thwi,tij->thwj',points[None]-pos[:,None,None],rot)
    pix=np.stack([191.5-276*local[...,1]/local[...,0]-GX,107.5-276*local[...,2]/local[...,0]-GY],axis=-1)
    fields=[]
    for small in pix.reshape(8,6,*GX.shape,2).mean(1).astype('f4'):
        uv=cv2.remap(small,*EXPAND,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        fields.append(cv2.convertMaps(X-uv[...,0],Y-uv[...,1],cv2.CV_16SC2))
    return fields
def pixel_project(xyz,path):
    rot,pos=rt(path);local=(xyz[None]-pos[:,None,:])@rot
    return np.array([191.5,107.5])-276*local[:,:,1:]/local[:,:,:1],local[:,:,0]
