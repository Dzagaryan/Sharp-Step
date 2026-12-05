"""Row-resolved replay of the original Go2 scene and held-out camera poses."""
import argparse
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORPUS = ROOT / "runs/go2-gs-corpus-v1"
sys.path.insert(0, str(ROOT / "control_gs"))
from render import Renderer, W, H, TILE, to_uint8

IDS = np.r_[36:48,90:102]
READOUT = .008
ROW = np.linspace(-READOUT / 2, READOUT / 2, H)
ELECTRONS_8MS = 1000.


def source(route):
    motion = CORPUS / "motion" / f"{route:02d}.npz"
    return Renderer(motion, json.loads(motion.with_suffix(".json").read_text())["scene_seed"], True)


def render(route):
    view = source(route)
    lens = view.lens.copy()
    lib = ctypes.CDLL(str(HERE / "rs.so"))
    call = lib.integrate_rows
    call.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*6 + [ctypes.c_int,ctypes.c_void_p]
    call.restype = None
    data = {name: [] for name in ("sharp","depth","ids","p","r","raw8","raw20","rowsharp")}
    for idx in IDS:
        t = view.centers[idx]
        p, r = view.poses(np.array([t]))
        view.paint(p[0], r[0])
        for name,item in (("sharp",to_uint8(view.linear.astype("f8"))),("depth",view.depth.copy()),("ids",view.ids.copy()),("p",p[0]),("r",r[0])):
            data[name].append(item)
        for ms, name in ((8,"raw8"),(20,"raw20"),(0,"rowsharp")):
            n = 16 if ms else 1
            offsets = ((np.arange(n)+.5)/n - .5) * ms/1000
            times = t + offsets[:,None] + ROW
            pos, rot = view.poses(times.ravel())
            loc = np.ascontiguousarray((pos-view.origin)@view.basis)
            orient = np.ascontiguousarray(view.basis.T@rot)
            out = np.empty((H,W,3),np.float32)
            args = [v.ctypes.data for v in (lens,loc,orient,view.bounds,view.boxes,view.atlas)]
            call(n,H,W,*args,TILE,out.ctypes.data)
            if ms:
                rng = np.random.default_rng(np.random.SeedSequence([11093,route,int(idx),ms]))
                electrons = ELECTRONS_8MS * ms / 8
                out = (rng.poisson(out*electrons) + rng.normal(0,3,out.shape))/electrons
            data[name].append(to_uint8(out))
    with np.load(CORPUS/"frames"/f"{route:02d}.npz") as archive:
        np.testing.assert_array_equal(np.array(data["sharp"]), archive["target"][IDS])
    folder = HERE / "acquisitions"; folder.mkdir(exist_ok=True)
    temp=folder/f"{route}-tmp.npz"
    np.savez(temp, frame_id=IDS, time=view.centers[IDS], **{k:np.array(v) for k,v in data.items()})
    temp.replace(folder/f"{route}.npz")
    print(f"render {route} complete",flush=True)

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    parser=argparse.ArgumentParser();parser.add_argument("--jobs",type=int,default=5);parser.add_argument("routes",type=int,nargs="*",default=list(range(51,61)))
    args=parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool: list(pool.map(render,args.routes))
