"""Classify one delivered RGB without crop, clock, camera geometry, or external state."""
import cv2
import numpy as np


def largest(mask):
    count,_,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    return int(stats[1:,cv2.CC_STAT_AREA].max()) if count>1 else 0


def detect(rgb):
    if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError("Expected a single uint8 RGB image")
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    red=largest((r>=80)&(r-g>=55)&(r-b>=45))
    green=largest((g>=80)&(g-r>=55)&(g-b>=45))
    label="unknown"
    if red>=64 and red>=2*green:label="stop"
    elif green>=64 and green>=2*red:label="go"
    return dict(decision=label,red_component_px=red,green_component_px=green)
