"""One causal two-observation RGB fusion with exposure-dependent shot and read variances."""
import sys
from pathlib import Path
from time import perf_counter_ns

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
sys.path[:0]=[str(PROJECT/"control_gs"),str(PROJECT/"restoration"),str(PROJECT)]
import cv2
import numpy as np
from temporal_photon_gs import HEIGHT, WIDTH, grey_half, optical_maps, oracle_maps, warp
from photon_restore import filter_rgb


class RGBAlignment:
    def __init__(self):
        self.dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def prepare(self,current):
        return grey_half(current)

    def align(self,i,j,current,previous):
        return optical_maps(current,previous,self.dis)


class DiagnosticAlignment:
    def __init__(self,depth,position,rotation):
        self.truth={"depth_z_m":depth,"origin":position,"rotation":rotation}

    def prepare(self,current):
        return None

    def align(self,i,j,current,previous):
        return oracle_maps(self.truth,i,j)


def shot_read_variance(intensity,ms):
    gain=255/(1000*ms/8.)
    return intensity*gain+9*gain**2


class Temporal:
    def __init__(self,alignment):
        self.alignment=alignment
        self.history=[]
        self.index=0

    def restore(self,raw,ms):
        current=filter_rgb(raw,1000,ms)
        intermediate=perf_counter_ns()
        prepared=self.alignment.prepare(current)
        rgb=current.astype(np.float32)
        intensity=np.maximum(rgb.mean(-1),0)
        current_v=shot_read_variance(intensity,ms)
        same_sigma=2.5+.65*np.sqrt(current_v)
        den=2*same_sigma*same_sigma
        total=rgb.copy()
        mass=np.ones((HEIGHT,WIDTH),np.float32)
        for lag,(index,prior,previous_gray,previous_ms) in enumerate(reversed(self.history),1):
            mapping,valid=self.alignment.align(self.index,index,prepared,previous_gray)
            warped=warp(prior,mapping).astype(np.float32)
            diff=warped-rgb
            distance=cv2.blur(np.mean(diff*diff,axis=-1),(3,3))
            lag_weight=1. if lag==1 else .7
            if previous_ms==ms:
                weight=np.exp(-distance/den)*lag_weight*valid
            else:
                previous_v=shot_read_variance(intensity,previous_ms)
                sigma=2.5+.65*np.sqrt((current_v+previous_v)/2.)
                weight=np.exp(-distance/(2*sigma*sigma))*lag_weight*valid*(current_v/previous_v)
            total+=warped*weight[...,None]
            mass+=weight
        self.history=(self.history+[(self.index,current,prepared,ms)])[-2:]
        self.index+=1
        result=np.rint(np.clip(total/mass[...,None],0,255)).astype(np.uint8)
        return result,intermediate
