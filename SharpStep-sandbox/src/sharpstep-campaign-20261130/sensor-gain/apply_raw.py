"""Restore a measured RGGB sequence and write a suggested gain for the next image."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from camera import OpenCVGraph, TensorRTGraph
from native import NativeCamera, next_gain


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,help="NPZ with raw[N,H,W], centers, applied modes, dose and ms")
    parser.add_argument("profiles",type=Path,help="JSON mapping mode names to calibrated profiles")
    parser.add_argument("output",type=Path)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--backend",choices=("opencv","tensorrt"),default="opencv")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    config=json.loads(args.profiles.read_bytes())
    profiles,allowed=config["profiles"],config["selectable"]
    graph=(OpenCVGraph if args.backend=="opencv" else TensorRTGraph)(args.model)
    proc=NativeCamera(graph)
    output,suggestions=[],[]
    with np.load(args.input,allow_pickle=False) as data:
        raw,centers,applied=data["raw"],data["centers"],data["applied"]
        if len(centers)!=len(raw) or len(raw)!=len(applied) or not len(raw):
            raise ValueError("Mismatched or empty capture stream")
        dose,ms=[np.broadcast_to(data[k],(len(raw),)) for k in ("dose","ms")]
        for i,frame in enumerate(raw):
            mode=str(applied[i])
            output.append(proc.process(frame,centers[i],dose[i],ms[i],profiles[mode]))
            suggestions.append(next_gain(profiles,frame,mode,mode,allowed))
    np.savez_compressed(args.output,rgb=np.stack(output),suggested_after_frame=suggestions)


if __name__=="__main__":
    main()
