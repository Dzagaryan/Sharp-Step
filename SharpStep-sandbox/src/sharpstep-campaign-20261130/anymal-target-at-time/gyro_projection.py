"""Portable pixel transport with a bounded gyroscope packet prefix; no image inputs."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


class GyroProjection:
    """Integrates a bounded prefix of body angular velocities in optical camera axes."""

    def __init__(self, times, body_rates, cutoff, body_to_camera, K, D=None,
                 row_seconds=0.0, center_row=0.0, max_gap=0.012):
        self.K = np.asarray(K, dtype=float).reshape(3, 3)
        self.D = None if D is None else np.asarray(D, dtype=float).reshape(4)
        self.row_seconds, self.center_row = float(row_seconds), float(center_row)
        times = np.asarray(times, dtype=float)
        rates = np.asarray(body_rates, dtype=float)
        if times.ndim != 1 or rates.shape != (len(times), 3):
            raise ValueError("Expected ordered seconds and one angular velocity xyz per sample")
        # Mask before inspecting values, so a late packet can never change the result.
        allowed = times <= cutoff
        self.t = times[allowed]
        rotation = np.asarray(body_to_camera, dtype=float).reshape(3, 3)
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or abs(np.linalg.det(rotation)-1)>1e-6:
            raise ValueError("body_to_camera must be a proper rotation")
        self.rates = rates[allowed] @ rotation.T
        if len(self.t)<2 or not (np.isfinite(self.t).all() and np.isfinite(self.rates).all()):
            raise ValueError("Insufficient finite gyro history")
        dt = np.diff(self.t)
        if np.any(dt<=0) or np.any(dt>max_gap) or cutoff-self.t[-1]>max_gap:
            raise ValueError("Missing or out-of-order gyro packets")
        # Right-handed local angular velocity. Q maps camera vectors into initial axes.
        steps = Rotation.from_rotvec((self.rates[:-1]+self.rates[1:])*(dt/2)[:,None]).as_matrix()
        self.Q = np.empty((len(self.t),3,3))
        self.Q[0] = np.eye(3)
        for i, step in enumerate(steps):
            self.Q[i+1] = self.Q[i] @ step

    def orientation(self, times):
        t = np.atleast_1d(times).astype(float)
        idx = np.searchsorted(self.t, t, side="right")-1
        if (idx<0).any() or not np.isfinite(t).all():
            raise ValueError("Orientation requested before available history")
        dt = t-self.t[idx]
        # Linear rate interpolation inside received history; constant rate after last packet.
        j = np.minimum(idx+1,len(self.t)-1)
        slope = (self.rates[j]-self.rates[idx])/np.maximum(self.t[j]-self.t[idx],1e-12)[:,None]
        inc = Rotation.from_rotvec(dt[:,None]*(self.rates[idx]+.5*slope*dt[:,None]))
        return Rotation.from_matrix(self.Q[idx])*inc

    def transport(self, xy, source_center, target_center):
        """Map observed source pixels into a scheduled future frame without seeing it."""
        p = np.asarray(xy,dtype=float).reshape(-1,2)
        if not len(p):
            return p.copy()
        if not np.isfinite(p).all() or not np.isfinite([source_center,target_center]).all():
            raise ValueError("Invalid image point or frame time")
        if self.D is None:
            rays = np.column_stack((p,np.ones(len(p)))) @ np.linalg.inv(self.K).T
        else:
            und=cv2.fisheye.undistortPoints(p[:,None],self.K,self.D)[:,0]
            rays=np.column_stack((und,np.ones(len(p))))
        ts=source_center+(p[:,1]-self.center_row)*self.row_seconds
        world=self.orientation(ts).apply(rays)
        estimate=p
        for _ in range(3 if self.row_seconds else 1):
            tt=target_center+(estimate[:,1]-self.center_row)*self.row_seconds
            dest=self.orientation(tt).inv().apply(world)
            if np.any(dest[:,2]<=0):
                raise ValueError("A transported ray falls behind the camera")
            if self.D is None:
                out=dest @ self.K.T
                estimate=out[:,:2]/out[:,2,None]
            else:
                estimate=cv2.fisheye.projectPoints(dest[:,None],np.zeros(3),np.zeros(3),self.K,self.D)[0][:,0]
        return estimate
