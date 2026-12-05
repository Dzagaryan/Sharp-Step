"""Yaw feature from published records and an optional explicit time-tagged command packet."""
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OFF=np.array([-.240,-.160,-.120,-.080,-.040,-.020,0.,.010])


def setpoint(packet,query):
    """50 Hz zero-order hold of the stated step or ramp, with an optional scheduled return."""
    start=packet["starts_s"]
    k=np.floor((query-start)/.020+1e-9)
    if packet["ramp_s"]>0:
        frac=np.clip((k+1)*.020/packet["ramp_s"],0.,1.)
    else:
        frac=(k>=0).astype(float)
    levels=packet["initial_yaw"]+frac*(packet["yaw_rad_s"]-packet["initial_yaw"])
    if packet.get("end_s") is not None:
        levels=np.where(query>=packet["end_s"]-1e-12,packet["return_yaw"],levels)
    return levels


def feature(center,cutoff,arrival,yaw,packet=None):
    query=center+OFF
    ix=np.searchsorted(arrival,np.minimum(query,cutoff)+1e-12,side="right")-1
    if np.any(ix<0):
        raise ValueError("No historical issued command available")
    x=np.asarray(yaw[ix],dtype=float)
    if packet is not None and packet["arrived_s"]<=cutoff+1e-12:
        use=query>cutoff+1e-12
        x[use]=setpoint(packet,query[use])
    return x


def correction(center,cutoff,arrival,yaw,params,packet=None):
    x=feature(center,cutoff,arrival,yaw,packet)
    return ((x/params["scale"])@params["weights"]).reshape(5,6)
