"""Run the registered two-capture experiment on native Go2 motion."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"exposure-choice"))
import capture as optical
from capture import motion, render
sys.path.insert(0, str(optical.OLD/"dynamics-baseline"))
from fusion import F, RAYS, maps, measured_rotation, merge, project


def photograph(rad, key, scene, light, duration):
    noise = optical.TileNoise(scene, light, "serial", pin=False)
    noise.prepare(key, duration)
    raw = noise.acquire(rad, key, duration)
    noise.close()
    return raw, optical.filter_rgb_exact(raw, light, duration)


def family(job):
    phase, source, name, specs = job
    out = HERE/"data"/phase/(name+".json")
    if out.exists():
        return name
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for j, branch in enumerate(optical.BRANCHES):
        spec = specs[branch]
        folder = source/"physical"/spec["clip_id"]
        data = motion.load_streams(folder/"physics/trajectory.npz", 0)
        receipt = motion.packet(folder)
        other = specs[optical.BRANCHES[(j+1)%3]]["clip_id"]
        wrong = motion.packet(source/"physical"/other)
        b = receipt["packet"]["apply_sim_s"]
        center, cut = b+.015, b-.005
        query, _, _, _, _ = optical.geometry(source, spec)
        pp, rr = query(np.array([center-1/30, center]))
        cam = render.Renderer.from_pose(pp[0], rr[0], spec["scene_seed"], True)
        cam.call = optical.fast_sharp()
        sharp = render.to_uint8(optical.integrated(cam, query, center, 0))
        cam.paint(pp[1], rr[1])
        depth = cam.depth.copy()
        np.testing.assert_allclose(cam.lens, [276., 276., F[0,0], F[1,0]], atol=1e-8)
        world = (RAYS*depth[..., None]) @ rr[1].T + pp[1]
        single = {}
        for ms in optical.DURATIONS:
            rad = optical.integrated(cam, query, center, ms)
            for light in optical.LIGHTS:
                single[light, ms] = photograph(rad, 27500, spec["scene_seed"], light, ms)
                rows.append(dict(branch=branch, schedule="single", light=light, method="fixed"+str(ms),
                                 metrics=optical.image_metrics(single[light, ms][1], sharp)))
        for schedule, gap in (("ordinary", 1/30), ("double", .012)):
            t0 = center-gap
            p0, r0 = query(np.array([t0]))
            oracle = project((world-p0[0])@r0[0])
            earlier = optical.integrated(cam, query, t0, 8)
            t, gyro = data["time_s"], data["imu"][:, :3]
            rot = [measured_rotation(t, gyro, t0, center, expiry, cmd) for expiry, cmd in
                   ((center+.004, None), (cut, None), (cut, receipt), (cut, wrong))]
            for light in optical.LIGHTS:
                _, current = single[light, 8]
                _, prev = photograph(earlier, 27501, spec["scene_seed"], light, 8)
                for method, coords, registration_ms in maps(prev, current, *rot, oracle):
                    for gated in (False, True):
                        tic = time.perf_counter_ns()
                        img = merge(prev, current, coords, gated)
                        ms = registration_ms + (time.perf_counter_ns()-tic)/1e6
                        rows.append(dict(branch=branch, schedule=schedule, light=light,
                                         method=method+("_gate" if gated else ""), ms=ms,
                                         metrics=optical.image_metrics(img, sharp)))
    temp = out.with_suffix(".tmp")
    motion.write(temp, dict(family=name, rows=rows))
    temp.replace(out)
    return name


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["dev", "transfer", "fresh"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for key in pool.map(family, optical.jobs(args.phase)):
            print("committed", key, flush=True)
