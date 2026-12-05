"""GrandTour data clocks, intrinsics, relative gyro orientation and row-specific image traces."""
import json
from pathlib import Path
import sys
import tarfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[2]
sys.path[:0] = [str(PROJ), str(PROJ/"cache/grandtour-cadence/python")]
from grandtour_read import FEET, zarr_array

CACHE = PROJ / "cache/grandtour-exposure"
SPEC = json.loads((PROJ/"grandtour_exposure_protocol.json").read_text())
MISSIONS = SPEC["holdout"]


def read(folder, stream, fields):
    with tarfile.open(folder/(stream+".tar")) as f:
        attrs = json.load(f.extractfile(stream+"/.zattrs"))
        data = {field:zarr_array(f, stream+"/"+field) for field in fields}
    return attrs, data


def frame(attrs):
    t = attrs["transform"]
    assert t["base_frame_id"] == "box_base"
    return Rotation.from_quat([t["rotation"][q] for q in "xyzw"])


class Reference:
    def __init__(self, tag):
        folder = CACHE/tag
        ca, cam = read(folder, "hdr_front", ["timestamp","sequence_id"])
        ga, imu = read(folder, "stim320_imu", ["timestamp","ang_vel"])
        _, state = read(folder, "anymal_state_state_estimator", ["timestamp", *[f+"_state" for f in FEET]])
        self.origin = cam["timestamp"][0]
        self.ts = cam["timestamp"]-self.origin
        self.seq = cam["sequence_id"]
        self.st = state["timestamp"]-self.origin
        self.t = imu["timestamp"]-self.origin
        self.rise = np.zeros(len(self.st),bool)
        for f in FEET:
            v = state[f+"_state"]
            assert np.isin(v, [0,1,2]).all()
            self.rise[1:] |= (v[:-1]==0) & (v[1:]==1) & (np.diff(self.st)<=.020)
        self.rise = self.st[self.rise]
        self.state_gaps = np.r_[0,np.cumsum(np.diff(self.st) > .020)]
        self.axes = frame(ca).inv() * frame(ga)
        self.omega = self.axes.apply(imu["ang_vel"])
        info = ca["camera_info"]
        assert info["width"] == 1920 and info["height"] == 1280 and info["distortion_model"] == "equidistant"
        self.k = np.array(info["K"]).reshape(3,3)
        self.k[:2] /= 4
        self.k[:2,2] -= .375  # area-resize pixel-center convention
        self.d = np.array(info["D"])
        dt = np.diff(self.t)
        self.gaps = np.r_[0,np.cumsum(dt > .006)]
        incremental = Rotation.from_rotvec((self.omega[:-1]+self.omega[1:])*dt[:,None]/2).as_matrix()
        self.cumulative = np.empty((len(dt)+1,3,3))
        self.cumulative[0] = np.eye(3)
        for i in range(len(dt)):
            self.cumulative[i+1] = self.cumulative[i] @ incremental[i]

    def covered(self, start, end):
        a = np.searchsorted(self.t, start, "right")-1
        b = np.searchsorted(self.t, end, "left")
        return 0 <= a < b < len(self.t) and self.gaps[a] == self.gaps[b]

    def at(self, times):
        query = np.asarray(times)
        i = np.searchsorted(self.t, query,"right")-1
        delta = query-self.t[i]
        slope = (self.omega[i+1]-self.omega[i])/(self.t[i+1]-self.t[i])[...,None]
        tiny = Rotation.from_rotvec(self.omega[i]*delta[...,None] + .5*slope*delta[...,None]**2)
        return Rotation.from_matrix(self.cumulative[i]) * tiny

    def window(self, ids):
        t = self.ts[ids]
        spacing = np.diff(t)
        if not (np.all(np.diff(self.seq[ids]) == 1) and ((spacing >= .09) & (spacing <= .11)).all()):
            return dict(eligible=False, reason="camera_gap")
        if not self.covered(t[0]-.018,t[-1]+.018):
            return dict(eligible=False, reason="gyro_gap")
        ref = self.at(t[0]).inv()*self.at(t[-1])
        variants = [self.at(t[0]+a*.008).inv()*self.at(t[-1]+b*.008) for a in (-1,1) for b in (-1,1)]
        sensitivity = max(np.rad2deg((ref.inv()*v).magnitude()) for v in variants)
        points = np.array([[x*480,y*320] for x in (.25,.5,.75) for y in (.3,.5,.7)])
        rays = cv2.fisheye.undistortPoints(points[:,None],self.k,self.d)[:,0]
        xyz = np.column_stack([rays, np.ones(len(rays))])
        trace = []
        for midpoint in t:
            rowtimes = midpoint + (4*points[:,1]+1.5-640)*.000025
            rot = self.at(rowtimes-.0055).inv()*self.at(rowtimes+.0055)
            new = rot.inv().apply(xyz)
            endpts = cv2.fisheye.projectPoints(new[:,None],np.zeros(3),np.zeros(3),self.k,self.d)[0][:,0]
            trace.append(float(np.quantile(np.linalg.norm(endpts-points,axis=1), .9)))
        c = t[0]-.0305
        i, j = np.searchsorted(self.st,[c-.040,c],"right")-1
        good_state = i >= 0 and j < len(self.st) and max(c-.040-self.st[i], c-self.st[j]) <= .02
        good_state = good_state and self.state_gaps[i] == self.state_gaps[j]
        contact = bool(np.searchsorted(self.rise,c,"right") > np.searchsorted(self.rise,c-.04,"right")) if good_state else None
        return dict(eligible=True, pose=ref.as_rotvec().tolist(), angle_deg=float(np.rad2deg(ref.magnitude())),
                    rowtime_max_shift_deg=float(sensitivity), trace_px=trace, contact=contact,
                    seq=[int(n) for n in self.seq[ids]], duration_s=float(t[-1]-t[0]),
                    axis_quat=self.axes.as_quat().tolist())

