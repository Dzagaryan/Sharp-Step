"""Render the preregistered ordinary 30 Hz acquisitions from fixed native trajectories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import os
import json
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OLD = ROOT/"runs/sharpstep-campaign-20261128"
sys.path.insert(0, str(HERE.parents[1]/"motion-guided-track"))
import run as reference
s = importlib.util.spec_from_file_location("exposure_imaging", HERE.parents[1]/"exposure-choice/capture.py")
optics = importlib.util.module_from_spec(s)
s.loader.exec_module(optics)


def render(spec):
    key = spec["clip_id"]
    ledger = HERE/"outcomes"/(key+".json")
    outcome = HERE/"images"/key/"complete.json"
    if outcome.exists():
        return key
    while not ledger.exists():
        time.sleep(.5)
    eligible = reference.read(ledger)["eligible_frames"]
    windows = [a for a in (38, 98) if set(range(a-1, a+12)).issubset(eligible)]
    outcome.parent.mkdir(parents=True, exist_ok=True)
    if windows:
        camera = reference.Renderer(HERE/"motion"/(key+".npz"), spec["scene_seed"], True)
        reference.area.HERE = HERE
        reference.area.correct(camera, key)
        camera.call = optics.fast_sharp()
        for start in windows:
            ids = np.arange(start-1, start+12)
            common = {}
            sh, dep = [], []
            centers = camera.centers[ids]
            pos, rot = camera.poses(centers)
            for j, (f, t) in enumerate(zip(ids, centers)):
                sh.append(reference.to_uint8(optics.integrated(camera, camera.poses, t, 0)))
                camera.paint(pos[j], rot[j])
                dep.append(camera.depth.copy())
                for ms in optics.DURATIONS:
                    if j==0 and ms!=8:
                        continue
                    rad = optics.integrated(camera, camera.poses, t, ms)
                    if not np.isfinite(rad).all() or rad.min()<0 or rad.max()>1+1e-6:
                        raise ValueError("Invalid integrated radiance")
                    for light in optics.LIGHTS:
                        sampler = optics.TileNoise(spec["seed"]+613393, light, "serial", pin=False)
                        sampler.prepare(int(f), ms)
                        raw = sampler.acquire(rad, int(f), ms)
                        sampler.close()
                        common.setdefault(f"raw_{light}_{ms}", []).append(raw)
            truth, n_all = reference.anchors(sh[1], np.stack(dep[1:]), pos[1:], rot[1:])
            # Store the raw bytes so an independent verifier can reproduce any arm.
            common.update(sharp=np.stack(sh), centers=centers, truth=truth, n_all=n_all)
            dest = outcome.parent/f"{start}.npz"
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp, **{k:np.asarray(v) for k,v in common.items()})
            tmp.replace(dest)
    reference.write_json(outcome, dict(key=key, windows=windows, eligible=eligible))
    return key


if __name__=="__main__":
    rows = reference.read(HERE/"design.json")["clips"]
    with ProcessPoolExecutor(8) as pool:
        for key in pool.map(render, rows):
            print("images", key, flush=True)
