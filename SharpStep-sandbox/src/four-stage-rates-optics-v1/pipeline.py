"""Deployable per-frame camera policy and motion-conditioned post processing."""
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"north-star-readout-bench-v1"))
from optimized import filter_rgb_exact

HEIGHT, WIDTH = 216, 384
FOCAL = 276.
DEPTH = 2.0
READOUT = .008
Y, X = np.indices((HEIGHT,WIDTH),dtype="f4")
LEFT = ((WIDTH-1)/2-X)/FOCAL
UP = ((HEIGHT-1)/2-Y)/FOCAL
ROW = READOUT*(Y/(HEIGHT-1)-.5)
BORDER = cv2.BORDER_REFLECT101


def choose_ms(twist):
    sweep_px = .020 * FOCAL * (np.linalg.norm(twist[3:]) + np.linalg.norm(twist[:3])/DEPTH)
    return 8 if sweep_px > 2. else 20


def flow(twist):
    vx, vy, vz, wx, wy, wz = np.asarray(twist,dtype="f4")
    # Derivative of the static ray's coordinates in the moving FLU frame.
    forward = -vx/DEPTH - wy*UP + wz*LEFT
    left = -vy/DEPTH - wz + wx*UP
    up = -vz/DEPTH - wx*LEFT + wy
    return -FOCAL*(left-LEFT*forward), -FOCAL*(up-UP*forward)


def rectify(raw, twist):
    dx, dy = flow(twist)
    # Source row time depends on its projected vertical displacement during readout.
    t = ROW / (1. - (READOUT/(HEIGHT-1))*dy)
    image = cv2.remap(raw,X+dx*t,Y+dy*t,cv2.INTER_LINEAR,borderMode=BORDER)
    return image,dx,dy


def restore(image, dx, dy, exposure_ms):
    image = filter_rgb_exact(image, 1000., exposure_ms)
    # Symmetric three-point quadrature matches the second moment of a uniform exposure.
    half = (exposure_ms/1000.) / np.sqrt(6.)
    ox, oy = dx*np.float32(half), dy*np.float32(half)
    plus = cv2.remap(image,X+ox,Y+oy,cv2.INTER_LINEAR,borderMode=BORDER)
    minus = cv2.remap(image,X-ox,Y-oy,cv2.INTER_LINEAR,borderMode=BORDER)
    neighbors = cv2.addWeighted(plus,.5,minus,.5,0.)
    # b_hat = .5*image + .5*neighbors; first residual restoration step with gain .7.
    return cv2.addWeighted(image,1.35,neighbors,-.35,0.)
