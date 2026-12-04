"""One-frame CPU global-shutter restoration from a causal exposure-pose estimate."""
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

H, W = 216, 384
FX, CX, CY = 276., 191.5, 107.5
KNOTS = np.linspace(-.010,.010,5)
RUN = Path(__file__).resolve().parents[1] / "runs/go2-gs-stream-benchmark-v1"


def angular_pose(gyro_flu_rad_s):
    """Constant-rate fallback for controllers exposing only body-frame angular rate."""
    pose = np.zeros((5,6),np.float32)
    pose[:,3:] = KNOTS[:,None]*np.asarray(gyro_flu_rad_s,dtype=np.float32)
    return pose


class FastGSDecoder:
    """Streamed linear RGB deblurring. Call restore(raw_rgb_uint8, pose_5x6)."""
    def __init__(self, weights=None):
        self.weights=np.load(RUN/'fast-weights.npy') if weights is None else np.asarray(weights)
        y,x=np.mgrid[:H,:W].astype(np.float32)
        self.x, self.y=x,y
        # Homogeneous in pixel coordinates, converted to FLU at constant 1.5 m.
        self.points=1.5*np.stack((np.ones_like(x),(CX-x)/FX,(CY-y)/FX),axis=-1)

    def basis(self, raw, pose):
        if raw.shape!=(H,W,3) or raw.dtype!=np.uint8 or np.shape(pose)!=(5,6):
            raise ValueError("Expected 216x384 uint8 RGB and 5x6 center-relative FLU pose")
        img=raw.astype(np.float32)
        bands=[img-cv2.GaussianBlur(img,(3,3),0),img-cv2.GaussianBlur(img,(7,7),0)]
        if not np.any(pose[[0,-1]]):
            return bands+[np.zeros_like(img)]
        endpoints=[]
        for end in pose[[0,-1]]:
            rotation=Rotation.from_rotvec(end[3:]).as_matrix().astype(np.float32)
            local=cv2.transform(self.points-end[:3],rotation.T)
            inv=-FX / np.maximum(local[:,:,0],.10)
            u,v=CX+local[:,:,1]*inv,CY+local[:,:,2]*inv
            endpoints.append(cv2.remap(img,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
        return bands+[img-cv2.addWeighted(endpoints[0],.5,endpoints[1],.5,0)]

    def restore(self, raw, pose):
        image=raw.astype(np.float32)
        for weight,band in zip(self.weights,self.basis(raw,pose)):
            cv2.scaleAdd(band,float(weight),image,dst=image)
        return np.rint(image).clip(0,255).astype(np.uint8)

class ResidualWienerDecoder:
    """Shared TRAIN-calibrated Wiener residual for identical S/C processing."""
    def __init__(self):
        import importlib.util
        import json
        import sys
        source=RUN.parent/'north-star-motion-dev-v1'
        sys.path.insert(0,str(source))
        # gs_residual supplies the precise kernel/padding and trained coefficients.
        module_spec=importlib.util.spec_from_file_location("sharpstep_wiener_residual",source/"gs_residual.py")
        module=importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        self.inverse,self.texture=module.inverse,module.texture
        self.detail_weight,self.motion_weight=json.loads(module.PARAM.read_text())['shared_rgb_motion']

    def restore(self, raw, pose):
        base=raw.astype(np.float32)
        high=self.texture(raw)
        temporal=self.inverse(raw,pose).astype(np.float32)-base
        return np.rint(np.clip(base+self.detail_weight*high+self.motion_weight*temporal,0,255)).astype(np.uint8)
