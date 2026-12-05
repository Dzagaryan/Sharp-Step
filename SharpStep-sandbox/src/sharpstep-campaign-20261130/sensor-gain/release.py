from pathlib import Path
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import cv2
import numpy as np
import torch

from evaluate import BASE, HERE, RawCamera, Stream, mosaic
from sensor import PROFILES, record


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def make_fixture(profiles,root):
    rng=np.random.default_rng(95217)
    y,x=np.indices((216,384))
    mode=np.array([800,1600,2000,12800]*3)
    doses=np.repeat([125,8000,40],4)
    center=np.arange(12)/30
    source=Stream(RawCamera().model)
    raw,rgb,nxt=[],[],[]
    for i,iso in enumerate(mode):
        dx=x+3*i
        truth=np.stack((.1+.75*((dx//21+y//17)%2),.39+.32*np.sin(dx/27+y/16), .1+.64*(y/216)),axis=2)
        signal=np.take_along_axis(truth,((x%2)+(y%2))[...,None],axis=-1)[...,0]
        photons=rng.poisson(signal*doses[i])
        frame=record(photons,rng.normal(size=signal.shape),rng.normal(size=(216,1)),iso)
        (_,v),_=source.process(frame,iso,profiles[iso],doses[i],12)
        raw.append(frame)
        rgb.append(v)
        nxt.append(source.choose("read_opt",{k:profiles[k] for k in (800,2000)},i+1))
    np.savez_compressed(root/"example.npz",raw=raw,centers=center,applied=mode,dose=doses,ms=12)
    return np.stack(rgb),nxt


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    embedded=BASE/"embedded-camera"
    profiles={int(k):v["measured"] for k,v in json.loads((HERE/"calibrations.json").read_bytes()).items()}
    cargo={name:(embedded/name).read_bytes() for name in ("camera.py","history.py","mosaic.py","camera-fp16.onnx","camera-fp32.onnx")}
    cargo.update({name:(HERE/name).read_bytes() for name in ("native.py","calibrate.py","apply_raw.py")})
    config={"profiles":profiles,"selectable":["800","2000"]}
    cargo["profiles.json"]=(json.dumps(config,indent=2)+"\n").encode()
    cargo["README.txt"]=b"""Unpacked linear RGGB, uint16. Camera-specific profiles must be measured for each analog gain.
The example profiles are from simulated dark/flat measurements of published Sony A7S II settings.
Run python calibrate.py my-pairs.npz iso2000.json for one installed mode, then compose one JSON
map under "profiles" from applied mode names to calibration objects. A "selectable" array lists
the only modes suggested for the next image. The pairs NPZ holds dark[2,H,W], flats[L,2,H,W],
and white (native ADC saturation DN). Keep gain, exposure, temperature and sensor pipeline fixed.
Input to apply_raw.py has raw[N,216,384], increasing centers[N] in seconds, applied[N] actual gain
mode names/integers, dose (electrons mapped to RGB 255), and ms (exposure duration).
dose and ms may be scalar or per-frame. A real program must provide its own display exposure scale.
python apply_raw.py example.npz profiles.json output.npz --model camera-fp32.onnx
Output RGB is N,H,W,3 and contains a suggested_after_frame mode for each next capture.
The CLI processes an existing file. No camera gain or shutter is changed by this program.
For CUDA TensorRT provide a matching engine compiled on the target device and --backend tensorrt.
"""
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)/"native-gain"
        root.mkdir()
        expected,nxt=make_fixture(profiles,root)
        cargo["example.npz"]=(root/"example.npz").read_bytes()
        cargo["SHA256SUMS"]="".join(f"{sha(v)}  {k}\n" for k,v in sorted(cargo.items())).encode()
        archive=HERE/"sharpstep-native-gain.tar.gz"
        with tarfile.open(archive,"w:gz") as ar:
            for name,blob in sorted(cargo.items()):
                item=tarfile.TarInfo("native-gain/"+name)
                item.size=len(blob)
                ar.addfile(item,io.BytesIO(blob))
        dest=Path(work)/"isolated"
        dest.mkdir()
        with tarfile.open(archive) as ar:
            ar.extractall(dest,filter="data")
        dest=dest/"native-gain"
        subprocess.run(["sha256sum","-c","SHA256SUMS"],check=True,cwd=dest,stdout=subprocess.DEVNULL)
        env=dict(os.environ,PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH",None)
        checks={}
        for tag in ("fp32","fp16"):
            subprocess.run([sys.executable,"apply_raw.py","example.npz","profiles.json","out.npz","--model",f"camera-{tag}.onnx"],
                           cwd=dest,check=True,env=env)
            with np.load(dest/"out.npz") as q:
                np.testing.assert_array_equal(q["suggested_after_frame"].astype(int),nxt)
                delta=np.abs(q["rgb"].astype("i2")-expected)
                checks[tag]=dict(max_lsb=int(delta.max()),changed=int(np.count_nonzero(delta)),values=delta.size)
                assert delta.max()<=1
        for iso in PROFILES:
            target=dest/f"{iso}.json"
            subprocess.run([sys.executable,"calibrate.py",str((HERE/f"bench-{iso}.npz").resolve()),str(target)],cwd=dest,check=True,env=env)
            check=json.loads(target.read_bytes())
            assert all(check[k]==v for k,v in profiles[iso].items())
    (HERE/"package-check.json").write_text(json.dumps(dict(sha256=sha(archive.read_bytes()),bytes=archive.stat().st_size,
              frames=12,isolated=checks,profiles_recomputed=4),indent=2)+"\n")


if __name__=="__main__":
    main()
