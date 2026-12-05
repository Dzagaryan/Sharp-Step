"""Two- and five-knot variants of the original one-frame decoder at a fixed depth."""
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"control_gs"))
from stream_restore_gs import FastGSDecoder, FX, CX, CY
ORIGINAL=FastGSDecoder()
CONFIGS=("two-far","two-near","five-far","five-near")
POINTS={"far":ORIGINAL.points,"near":ORIGINAL.points*.5}
def isotropic(img):
    return [img-cv2.GaussianBlur(img,(size,size),0) for size in (3,7)]
def motion_basis(img,pose,scale):
    if not np.any(pose):return np.zeros_like(img),np.zeros_like(img)
    points=POINTS[scale]
    views={}
    for i in (0,1,3,4):
        p=pose[i]
        rot=Rotation.from_rotvec(p[3:]).as_matrix().astype("f4")
        local=cv2.transform(points-p[:3],rot.T)
        inv=-FX/np.maximum(local[:,:,0],.10)
        views[i]=cv2.remap(img,CX+local[:,:,1]*inv,CY+local[:,:,2]*inv,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    end=img-cv2.addWeighted(views[0],.5,views[4],.5,0)
    # 3*(raw - (v0+4*v1+2*raw+4*v3+v4)/12).
    middle=img-cv2.addWeighted(views[1],.5,views[3],.5,0)
    all_five=cv2.addWeighted(end,.5,middle,2.,0)
    return end,all_five
def get_bands(img,pose):
    assert np.max(np.abs(pose[2]))<1e-5
    result={}
    for scale in POINTS:
        two,five=motion_basis(img,pose,scale)
        result["two-"+scale]=two;result["five-"+scale]=five
    return result
def restore(image,bands,weights):
    y=image.copy()
    for w,b in zip(weights,bands,strict=True):cv2.scaleAdd(b,float(w),y,dst=y)
    return np.rint(y).clip(0.,255.).astype("u1")
