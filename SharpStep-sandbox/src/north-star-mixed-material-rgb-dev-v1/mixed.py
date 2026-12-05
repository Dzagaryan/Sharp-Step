"""Один причинный признак тона по предыдущим RGB и доступному текущему кадру."""
from collections import deque
from pathlib import Path
import sys

import cv2
import numpy as np

RUNS=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(RUNS/"north-star-wide-material-freshness-dev-v1"),
              str(RUNS/"north-star-moving-target-anticipation-dev-v1")]
from event_override import detect_event
from policy import marker


def hue(hsv, x, y, area):
    radius=int(np.clip(round(.23*np.sqrt(area)),5,12))
    px,py=round(x),round(y)
    if not (radius<=px<hsv.shape[1]-radius and radius<=py<hsv.shape[0]-radius):
        return None
    patch=hsv[py-radius:py+radius+1,px-radius:px+radius+1]
    h=patch[...,0].astype(np.int16)
    h[h>90]-=180
    keep=(h>=-7)&(h<=70)&(patch[...,1]>=80)&(patch[...,2]>=60)
    if keep.mean()<.60:
        return None
    ordered=np.sort(h[keep])
    trim=len(ordered)//4
    return float(ordered[trim:len(ordered)-trim].mean())


class Detector:
    def __init__(self, thresholds):
        self.thresholds=thresholds
        self.history=deque(maxlen=3)

    def read(self, index, rgb):
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        current_marker=marker(rgb)
        pure=detect_event(rgb)
        delta=None
        if len(self.history)>=2:
            old_i,old_x,old_y,*_=self.history[-2]
            i,x,y,area,_=self.history[-1]
            gap=index-i
            if 0<gap<=2 and index-old_i<=4:
                dx=float(np.clip((x-old_x)*gap/(i-old_i),-12,12))
                dy=float(np.clip((y-old_y)*gap/(i-old_i),-12,12))
                current=hue(hsv,x+dx,y+dy,area)
                if current is not None:
                    delta=current-float(np.median([row[-1] for row in self.history]))
        if current_marker is not None:
            x,y,area=current_marker
            measured=hue(hsv,x,y,area)
            if measured is not None:
                self.history.append((index,x,y,area,measured))
        sign=pure
        if sign is None and self.thresholds is not None and delta is not None:
            if delta < -self.thresholds["red"]:
                sign="red"
            elif delta > self.thresholds["green"]:
                sign="green"
        return dict(pure=pure,delta_h=delta,sign=sign)
