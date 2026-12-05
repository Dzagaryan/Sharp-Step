"""Use the trained SharpStep GS20 decoder on a saved RGB frame and center-relative camera poses."""
import argparse
import pickle
import cv2
import numpy as np
import torch
from experiment import HERE, Restorer, restore
from calibrated import apply

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rgb',help='384x216 RGB image readable by OpenCV')
    parser.add_argument('trajectory',help='NPY 5x6, FLU translation in meters, rotation vector in radians, at -10,-5,0,5,10 ms relative to the center')
    parser.add_argument('output',help='output PNG file')
    parser.add_argument('--photon-noise',action='store_true',help='calibrated 2500 electrons at white and read noise of 3 electrons')
    parser.add_argument('--full-correction',action='store_true',help='use the ungated rapid-motion decoder')
    args=parser.parse_args()
    bgr=cv2.imread(args.rgb,cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape!=(216,384,3):parser.error('Expected a 384x216 color frame')
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    pose=np.load(args.trajectory,allow_pickle=False)
    if pose.shape!=(5,6) or not np.isfinite(pose).all() or not np.allclose(pose[2],0,atol=1e-5):
        parser.error('Expected finite 5x6 camera poses relative to the central pose')
    net=Restorer().eval()
    net.load_state_dict(torch.load(HERE/'rapid.pt',weights_only=True))
    if args.full_correction:
        img=restore(net,rgb,pose,.02 if args.photon_noise else 0)
    else:
        with (HERE/'strength.pkl').open('rb') as f:reg=pickle.load(f)['rapid']
        img=apply(net,reg,rgb,pose,args.photon_noise)
    if not cv2.imwrite(args.output,cv2.cvtColor(img,cv2.COLOR_RGB2BGR)):
        raise OSError('Could not write output')
if __name__=='__main__':main()
