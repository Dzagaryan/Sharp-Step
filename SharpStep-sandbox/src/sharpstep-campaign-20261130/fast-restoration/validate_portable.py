from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import cv2
import numpy as np
import torch
from processor import HERE,FastProcessor

CHILD="""
import sys,time
from pathlib import Path
import cv2,torch,numpy as np
root=Path(sys.argv[1]);sys.path.insert(0,str(root))
from portable import Camera
cv2.setNumThreads(1);torch.set_num_threads(2)
with np.load(root/"fixture.npz") as z:
    times=[];result=[]
    for k,key in enumerate(z["keys"]):
        x=z["raw"][k];centers=z["centers"][k];light,ms=z["settings"][k]
        cam=Camera();out=[]
        for rgb,t in zip(x,centers):
            tic=time.perf_counter_ns();out.append(cam.process(rgb,t,light,ms));times.append((time.perf_counter_ns()-tic)/1e6)
        result.append(out)
    np.savez(root/"out.npz",colors=result,wall=times)
"""
def main():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    root=HERE/"portable"
    files=("__init__.py","runtime.py","history.py","video.pt","photon.cpp","README.md")
    methods={};arrays=[];settings=[];centers=[];expected=[];keys=[]
    source=HERE.parent/"fast-confirm/images"
    for key in ("0001","0016","0031","0046"):
        with np.load(source/key/"38.npz") as z:
            for l,ms in ((50,20),(200,12),(1000,8)):
                raw=z[f"raw_{l}_{ms}"][-12:];ts=z["centers"][-12:]
                ref=FastProcessor("video")
                expected.append(np.stack([ref.process(q,l,ms,t) for q,t in zip(raw,ts)]))
                arrays.append(raw);centers.append(ts);keys.append(key);settings.append([l,ms])
    expected=np.stack(expected)
    with tempfile.TemporaryDirectory() as a:
        fresh=Path(a);pkg=fresh/"portable";pkg.mkdir()
        for name in files:
            shutil.copyfile(root/name,pkg/name)
        np.savez(fresh/"fixture.npz",keys=keys,raw=arrays,settings=settings,centers=centers)
        for role in ("opencv","cpp"):
            if role=="cpp":
                subprocess.run(["c++","-O3","-std=c++17","-ffp-contract=off","-fPIC","-shared",str(pkg/"photon.cpp"),
                    "-o",str(pkg/"libphoton.so")],check=True)
            subprocess.run([sys.executable,"-I","-B","-c",CHILD,str(fresh)],cwd=fresh,check=True)
            with np.load(fresh/"out.npz") as z:
                v=z["colors"];diff=abs(v.astype("i2")-expected)
                methods[role]=dict(frames=len(v)*v.shape[1],values=int(diff.size),max_lsb=int(diff.max()),
                    changes=int((diff!=0).sum()),p50_p95_ms=np.quantile(z["wall"],[.5,.95]).tolist())
                assert diff.max()<=1 and (diff!=0).mean()<.0001,methods[role]
    with tarfile.open(HERE/"sharpstep-video-cpu.tar.gz","w:gz") as archive:
        for name in files:
            archive.add(root/name,arcname="portable/"+name)
    (HERE/"portable-verification.json").write_text(json.dumps(dict(methods=methods,cpus=sorted(os.sched_getaffinity(0)),
        files={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}),indent=1)+"\n")
if __name__=="__main__":
    main()
