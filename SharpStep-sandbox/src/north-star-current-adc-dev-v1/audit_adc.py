"""Only measured linear sensor codes enter the current-frame tone operator."""
import argparse
import ctypes
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
GAIN = HERE.parent / "north-star-photometric-gain-dev-v1"
sys.path.insert(0, str(GAIN))
from evaluate import (LIVE, PRE, MixtureDetector, dbp, digest, old, read, sensor_counts, convert)
cv2.setNumThreads(1)
kernel = ctypes.CDLL(str(LIVE/"weighted.so")).add_group
kernel.argtypes = [ctypes.c_int] * 6 + [ctypes.c_void_p] * 9
kernel.restype = None
tone = ctypes.CDLL(str(HERE/"tone.so")).tone
tone.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double]
tone.restype = ctypes.c_int


def convert_current(adc, target):
    rgb = np.empty(adc.shape, np.uint8)
    white = tone(adc.ctypes.data, rgb.ctypes.data, adc.shape[0]*adc.shape[1], target)
    return rgb, white


def sensor_for_case(path, output):
    previous = read(GAIN/"scores"/(path+".json"))
    src = read(PRE/"scores"/(path+".json"))
    row = previous["row"]
    spec = next(x for x in read(LIVE/"design.json")["clips"] if x["clip_id"] == row[0])
    t = np.asarray(src["centers"])
    pose,*_ = old.motion(LIVE/"cases"/path,t)
    pos,rot=pose(t)
    world=old.LampWorld(spec["scene_seed"],row[-1],spec["signal_s"])
    target=read(GAIN/"calibration.json")["q90_green"]
    names=("adc14/raw","adc14/Photon","adc8/raw","adc8/Photon")
    detectors={k:MixtureDetector() for k in names}
    metrics={k:[] for k in names}
    near={k:[] for k in names}
    per_frame=[]; sharpgray=[];depth=[]
    for i,center in enumerate(t):
        world.view.atlas=world.atlas["stop" if row[-1]=="stop" and center>=spec["signal_s"] else "go"]
        world.view.paint(pos[i],rot[i])
        sharp=old.to_uint8(world.view.linear)
        sharpgray.append(cv2.cvtColor(sharp,cv2.COLOR_RGB2GRAY));depth.append(world.view.depth.copy())
        times=center+old.FRACTIONS*.008
        linear,levels=old.integrated(world,kernel,spec,times,*pose(times))
        assert digest(linear)==src["exposure_hashes"][i][0][0]
        shot,noise,dose=sensor_counts(linear,spec["scene_seed"],i,8,levels)
        assert digest(convert(shot,noise,dose,None))==src["exposure_hashes"][i][0][1]
        adc14=np.rint(np.clip(np.minimum(shot,16383)+noise,0,16383)).astype(np.uint16)
        oldwhite=previous["frames"]["auto-F8"][i]["white"]
        raw8=convert(shot,noise,dose,oldwhite)
        assert dbp(raw8,sharp)==previous["photo"]["auto-F8/raw"][i][:2]
        adc8=np.rint(raw8.astype(np.float64)*(oldwhite/255)).clip(0,16383).astype(np.uint16)
        details={}
        for tag,adc in (("adc14",adc14),("adc8",adc8)):
            start=time.perf_counter_ns()
            raw,white=convert_current(adc,target)
            ready=time.perf_counter_ns()
            rgb=old.filter_rgb(raw,white,8)
            finish=time.perf_counter_ns()
            if i in (0,10,51,101):
                expected=max(32,min(16383,round(float(np.quantile(adc[:,:,1],.9))*255/target)))
                assert expected==white
                ref=np.rint(np.minimum(adc.astype(np.float64)*255/white,255)).astype(np.uint8)
                assert np.array_equal(raw,ref)
            details[tag]={"white":white,"tone_ms":(ready-start)/1e6,"total_ms":(finish-start)/1e6,
                          "fraction_zero":np.mean(raw==0),"fraction_clip":np.mean(raw==255),
                          "adc_high":int(np.count_nonzero(adc==16383))}
            for method,out in (("raw",raw),("Photon",rgb)):
                name=f"{tag}/{method}"
                detector=detectors[name](out)
                near[name].append(cv2.cvtColor(out,cv2.COLOR_RGB2GRAY))
                metrics[name].append({"psnr":dbp(out,sharp),"decision":detector["decision"],
                                      "red_pixels":detector["red_component_px"],"sha":digest(out)})
        per_frame.append(details)
    windows=[]
    for i in range(0,96,12):
        sl=slice(i,i+12)
        tr,_,_=old.reference_tracks(sharpgray[i],np.asarray(depth[sl]),pos[sl],rot[sl],max_depth=1.)
        keep=old.follow_tracks(sharpgray[sl],tr,2.)[0][-1] if tr.shape[1] else np.empty(0,bool)
        n=int(keep.sum());assert n==src["windows"][i]["support"]
        scores={}
        if n:
            for k in names:
                seen,err=old.follow_tracks(near[k][sl],tr,2.)
                scores[k]=[float(np.clip(np.nan_to_num(err[-1,keep]/2,nan=2),0,2).mean(dtype="f8")),float(seen[-1,keep].mean())]
        windows.append({"first":i,"support":n,"scores":scores})
    out={"row":row,"outputs":metrics,"frames":per_frame,"windows":windows}
    output.mkdir(exist_ok=True,parents=True)
    (output/(path+".json")).write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("path");ap.add_argument("--output",type=Path,default=HERE/"scores")
    args=ap.parse_args()
    sensor_for_case(args.path,args.output)
