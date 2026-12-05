"""Rebuild the transfer archive away from the worktree and compare on old VAL bytes."""

import hashlib, json, os, subprocess, sys, tarfile, tempfile
from pathlib import Path
import numpy as np
from oldval import get_input, encode
from camera import HERE

RUN = """
from pathlib import Path
import os,json,sys
import cv2,numpy as np,torch
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'mosaic_runtime'))
from camera import Camera,CFA
assert CFA==root/'mosaic_runtime'
from publish import Link
cv2.setNumThreads(1);torch.set_num_threads(2)
c=Camera();link=Link()
data=np.load(root/'input.npz')
values=0;worst=0;one=0;late=None
for j,t in enumerate(data['ts']):
    out=[]
    cks=data['clock'];arr=data['arrival'];w=data['w']
    for i in np.flatnonzero((arr<=t+.004)&(arr>(-np.inf if j==0 else data['ts'][j-1]+.004))):
        c.push_imu(float(cks[i]),float(arr[i]),w[i])
    import time
    link.begin(j,time.perf_counter_ns(),0 if j==1 else 1000)
    def pub(f,k,v):
        link.send(f,k,v);out.append(v)
    c.process(data['raw'][j].tobytes(),j,float(t),1000,8,pub,'csi2')
    assert link.selected==('none' if j==1 else 'candidate')
    e=abs(out[-1].astype('i2')-data['ref'][j]);values+=e.size;worst=max(int(e.max()),worst);one+=int((e!=0).sum())
c.close();link.close();print(json.dumps(dict(colors=values,max_lsb=worst,differing=one,deadline_zero_rejected=True)))
"""


def main():
    raw, ts, _, (clk, arr, w) = get_input("0031", 38, 1000, 8)
    with np.load(HERE / "references/0031/38-1000.npz") as z:
        ref = z["final"]
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        with tarfile.open(HERE / "mosaic-rggb12-runtime.tar.gz") as ar:
            for info in ar:
                path = Path(info.name)
                assert (
                    info.isfile()
                    and path.parts[0] == "mosaic_runtime"
                    and ".." not in path.parts
                )
                dest = folder / path
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(ar.extractfile(info).read())
        base = folder / "mosaic_runtime"
        subprocess.run(
            ["sha256sum", "-c", "SHA256SUMS"],
            cwd=base,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                "kernels.cpp",
                "-o",
                "kernels.so",
            ],
            cwd=base,
            check=True,
        )
        np.savez(
            folder / "input.npz",
            raw=np.stack([np.frombuffer(encode(v, "csi2"), "u1") for v in raw]),
            ts=ts,
            clock=clk,
            arrival=arr,
            w=w,
            ref=ref,
        )
        (folder / "driver.py").write_text(RUN)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        r = subprocess.run(
            [sys.executable, "-I", str(folder / "driver.py")],
            cwd=folder,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        output = json.loads(r.stdout)
        assert output["max_lsb"] <= 1
    (HERE / "package-check.json").write_text(json.dumps(output, indent=1) + "\n")


if __name__ == "__main__":
    main()
