"""Deterministic software-only RAW12 playback fixture and original FP32 output."""
import sys
import cv2
import numpy as np
import torch

from export import HERE, TRAIN
sys.path.insert(0, str(TRAIN))
from raw_camera.runtime import RawCamera


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(76349)
    root = RawCamera()
    y, x = np.indices((216,384))
    light = np.repeat([50,200,1000],4)
    ms = np.repeat([20,12,8],4)
    centers = np.arange(12)/30
    frames, output = [], []
    for i, t in enumerate(centers):
        z = x + 3*i
        color = np.stack((.1+.65*((z//23 + y//31)%2), .42+.3*np.sin(z/22+y/19),
                         .16+.43*(y/216) + .25*(z%57<10)),axis=2)
        site = ((x%2)+(y%2))
        value = np.take_along_axis(color,site[...,None],axis=2)[...,0]
        dose = light[i]*ms[i]/8
        measured = (rng.poisson(dose*value)+rng.normal(0,3,size=value.shape))/dose
        a = np.rint(128+3840*measured).clip(0,4095).astype("u2")
        frames.append(a)
        output.append(root.process(a,t,light[i],ms[i]))
    np.savez_compressed(HERE/"fixture.npz",raw=frames, centers=centers, expected=output, light=light, ms=ms, black=128, white=3968)


if __name__ == "__main__":
    main()
