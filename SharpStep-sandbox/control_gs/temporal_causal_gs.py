"""Sensor/command pose initialization for causal two-history GS photon filtering."""
from collections import deque

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from servo_motion import ServoMotion
from temporal_photon_gs import (Fusion,HEIGHT,WIDTH,PIXEL,RAY,flow_map,project_relative,
                                valid_bounds,warp)


def predict_nominal(motion,close_s,mode):
    """Use only delivered packets and the frozen close head, calibrated for GS20 ending at close_s."""
    return motion.predict(close_s-.010,close_s,mode=mode+"_joint")


class TemporalPoseTrack:
    def __init__(self):
        self.anchors={}
        self.last_center=None
        self.last_twist=None
        self.orient=Rotation.identity()
        self.xyz=np.zeros(3)
        self.fixed_points=1.5*RAY

    def push(self,index,center,knots):
        if index and (self.last_center is None or center<=self.last_center):
            raise ValueError("Expected increasing frame-center time")
        velocity=(np.asarray(knots[-1])-knots[0])/.020
        if self.last_center is not None:
            dt=center-self.last_center
            mean=.5*(velocity+self.last_twist)
            turn=mean[3:]*dt
            mid=self.orient*Rotation.from_rotvec(.5*turn)
            self.xyz+=mid.apply(mean[:3]*dt)
            self.orient=self.orient*Rotation.from_rotvec(turn)
        self.anchors[index]=(self.xyz.copy(),self.orient.as_matrix())
        self.anchors.pop(index-3,None)
        self.last_twist=velocity
        self.last_center=center

    def geometry(self,i,j):
        pi,ri=self.anchors[i];pj,rj=self.anchors[j]
        return project_relative(self.fixed_points,ri.T@rj,(pi-pj)@rj)[0]

    def refined_map(self,current,previous,i,j,dis):
        geometry=self.geometry(i,j)
        half=(cv2.resize(geometry,(WIDTH//2,HEIGHT//2),interpolation=cv2.INTER_AREA)+.5)*.5-.5
        approximation=warp(previous,half)
        residual_coordinates=flow_map(current,approximation,dis)
        m=warp(geometry,residual_coordinates)
        return m,valid_bounds(residual_coordinates)&valid_bounds(m)

    def align(self,current,previous,i,j,dis):
        forward,a=self.refined_map(current,previous,i,j,dis)
        back,b=self.refined_map(previous,current,j,i,dis)
        consistent=((warp(back,forward)-PIXEL)**2).sum(-1)<=4.
        reverse_valid=warp(b.astype(np.uint8),forward,cv2.INTER_NEAREST)>0
        return forward,a&consistent&reverse_valid


class LiveTemporalGS:
    """Call once per consecutive frame with causal pose, center seconds and exposure in ms."""
    def __init__(self,mode="C"):
        if mode not in ("S","C","rgb_flow"):raise ValueError(mode)
        self.mode=mode
        self.track=TemporalPoseTrack() if mode!="rgb_flow" else None
        self.fusion=Fusion(mode,2,initializer=self.track)
        self.index=0

    def restore(self,raw,center_s,exposure_ms,knots=None):
        if self.track is not None:
            if knots is None or np.shape(knots)!=(5,6):raise ValueError("Expected five causal central-frame FLU pose knots")
            self.track.push(self.index,center_s,knots)
        self.fusion.ms=exposure_ms
        output=self.fusion(raw,self.index)
        self.index+=1
        return output


class MotionInitializer(TemporalPoseTrack):
    """Replay adapter. Reads only native whitelisted sensor/issued streams; online state uses TemporalPoseTrack."""
    def __init__(self,src,ms,mode):
        if src.parent.parent.parent.name!="north-star-integrated-gs-v1":
            raise ValueError("Development-only timing adapter")
        with np.load(src/"physics/trajectory.npz") as z:
            self.times=z["time_s"]
            self.imu=z["imu"][0];self.joints=z["joints"][0];self.feet=z["contacts_n"][0]
            self.events=z["body_command_issued_s"];self.body=z["body_command_m_s_rad_s"][0]
            self.joint_targets=z["joint_target_issued_rad"][0]
            assert np.array_equal(self.events,z["joint_target_issued_s"])
            assert np.array_equal(self.events,z["body_command_available_s"])
            assert np.array_equal(self.events,z["joint_target_available_s"])
        self.ms,self.mode=ms,mode
        self.reset()

    def reset(self):
        super().__init__()
        self.motion=ServoMotion();self.next_telemetry=0;self.next_event=0;self.last=-1

    def ensure(self,index):
        if index<self.last:self.reset()
        for k in range(self.last+1,index+1):
            center=(k+.5)/30;close=center+self.ms/2000.
            while self.next_telemetry<len(self.times) and self.times[self.next_telemetry]<=close+1e-12:
                h=self.next_telemetry
                self.motion.telemetry(float(self.times[h]),self.imu[h,:3],self.imu[h,3:],self.joints[h,:12],self.joints[h,12:],self.feet[h])
                self.next_telemetry+=1
            while self.next_event<len(self.events) and self.events[self.next_event]<=close+1e-12:
                h=self.next_event
                self.motion.issued(float(self.events[h]),self.body[h],self.joint_targets[h])
                self.next_event+=1
            pose=predict_nominal(self.motion,close,self.mode)
            self.push(k,center,pose)
            self.last=k

    def align(self,current,previous,i,j,dis):
        self.ensure(i)
        return super().align(current,previous,i,j,dis)
