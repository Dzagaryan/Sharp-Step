"""Measure out-of-frame light with a wider version of exactly the same synthetic camera."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np
from crossed_exposures import clearance, reference, setup
from pixel_aperture import design
from convergence_validation import compare
from selection import digest
from shutter_visibility import rows, subsets
from study_data import HERE, save_json, write_rows
from data import read

ROOT = HERE / "outer-radiance"
HEIGHT, WIDTH, MARGIN = 216, 384, 24
V, U = np.mgrid[2:HEIGHT:4, 2:WIDTH:4]


def exterior_mask(margin):
    mask = np.ones((HEIGHT + 2*margin, WIDTH + 2*margin), dtype=bool)
    mask[margin:-margin, margin:-margin] = False
    return mask


class View:
    def __init__(self, scene, h, w, lens):
        if w % 4:
            raise ValueError("Four-ray rasterizer requires width divisible by four")
        self.scene = scene
        self.lens = np.ascontiguousarray(lens, dtype="f8")
        self.rgb = np.empty((h, w, 3), "f4")
        self.depth = np.empty((h, w), "f4")
        self.ids = np.empty((h, w), "u1")

    def paint(self, position, rotation):
        scene = self.scene
        p = np.ascontiguousarray(scene.basis.T @ (position - scene.origin))
        r = np.ascontiguousarray(scene.basis.T @ rotation)
        arg = [self.lens, p, r, scene.bounds, scene.boxes, scene.atlas]
        scene.call(*self.depth.shape, *(v.ctypes.data for v in arg), scene.atlas.shape[1],
                   self.rgb.ctypes.data, self.depth.ctypes.data, self.ids.ctypes.data)


def sample(image, u, v):
    h, w = image.shape[:2]
    u, v = u.clip(0, w-1), v.clip(0, h-1)
    i, j = u.astype(int), v.astype(int)
    a, b = (u-i)[..., None], (v-j)[..., None]
    k, l = np.minimum(i+1, w-1), np.minimum(j+1, h-1)
    return (1-b)*((1-a)*image[j, i] + a*image[j, k]) + b*((1-a)*image[l, i] + a*image[l, k])


def frame(scene, wide, small, center, basis, poses, sharp, native_check):
    fx, fy, cx, cy = scene.lens
    rays = np.stack((np.ones_like(U), (cx-U)/fx, (cy-V)/fy), axis=-1)
    wide.paint(center, basis)
    native = wide.rgb[MARGIN:-MARGIN, MARGIN:-MARGIN]
    encode = clearance.imaging.render.to_uint8
    encoded = encode(wide.rgb)
    np.testing.assert_array_equal(encoded[MARGIN:-MARGIN, MARGIN:-MARGIN], sharp)
    reflected = np.pad(native, ((MARGIN,MARGIN),(MARGIN,MARGIN),(0,0)), mode="reflect")
    total = np.zeros((4, *U.shape, 3), dtype="f8")
    n_out, n_beyond, n_invalid = 0, 0, 0
    for pos, rot in zip(*poses, strict=True):
        small.paint(pos, rot)
        if not np.all(np.isfinite(small.depth) & (small.depth > 0)):
            raise ValueError("Unavailable source depth")
        if native_check and not total[0].any():
            scene.paint(pos, rot)
            np.testing.assert_array_equal(scene.depth[V,U], small.depth)
            np.testing.assert_array_equal(scene.linear[V,U], small.rgb)
        points = ((rays*small.depth[...,None]) @ rot.T + (pos-center)) @ basis
        z = points[...,0]
        front = z > 1.e-9
        safe = np.where(front, z, 1)
        u, v = cx-fx*points[...,1]/safe, cy-fy*points[...,2]/safe
        inside = front & (u >= 0) & (u <= WIDTH-1) & (v >= 0) & (v <= HEIGHT-1)
        covered = front & (u >= -MARGIN) & (u <= WIDTH-1+MARGIN) & (v >= -MARGIN) & (v <= HEIGHT-1+MARGIN)
        outside = covered & ~inside
        n_out += (~inside).sum()
        n_beyond += (~covered).sum()
        n_invalid += (~front).sum()
        baseline = sample(native, u, v)
        total[0] += small.rgb
        total[1:] += baseline
        if outside.any():
            for n, source in ((2, reflected), (3, wide.rgb)):
                total[n][outside] += sample(source, u[outside]+MARGIN, v[outside]+MARGIN) - baseline[outside]
    total /= len(poses[0])
    if native_check:
        production = clearance.imaging.kernel(scene, *poses)[V,U]
        np.testing.assert_allclose(total[0], production, rtol=0, atol=1.e-6)
    errors = np.square((total[1:]-total[0])*255).mean(axis=(1,2,3))
    count = len(poses[0])*U.size
    return encoded[exterior_mask(MARGIN)], dict(zip(("replicate","reflect","true_ring"), errors),
        outside_fraction=n_out/count, beyond24_fraction=n_beyond/count, behind_fraction=n_invalid/count)


def route_job(spec):
    r, ids = spec
    key = r["key"]
    dest = ROOT / "routes" / key
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"ready.json").is_file():
        return
    pose, centers, pos, rot, scene = setup(r)
    _, sharp = reference(r)
    lens = scene.lens.copy()
    lens[2:] += MARGIN
    wide = View(scene, HEIGHT+2*MARGIN, WIDTH+2*MARGIN, lens)
    lens = scene.lens.copy()/4
    lens[2:] -= .5
    small = View(scene, *U.shape, lens)
    ring = np.lib.format.open_memmap(dest/"ring.partial.npy", mode="w+", dtype="u1",
                                     shape=(len(ids), int(exterior_mask(MARGIN).sum()), 3))
    output = []
    for n, j in enumerate(ids):
        t, weights = clearance.imaging.render.quadrature(centers[j:j+1], 20, 48)
        np.testing.assert_array_equal(weights, np.full(48, 1/48))
        ring[n], values = frame(scene, wide, small, pos[j], rot[j], pose(t[0]), sharp[j], n == 0)
        output.append(dict(family=r["family"], route=key, frame=j, ordinal=n, **values))
    ring.flush()
    (dest/"ring.partial.npy").replace(dest/"ring.npy")
    write_rows(dest/"frames.csv", output)
    save_json(dest/"ready.json", dict(frames=len(ids), native_sharp_checks=len(ids), checked_exposure_frame=ids[0]))
    print(key,len(ids),flush=True)


def register(jobs):
    from pathlib import Path
    files=[HERE/"exterior_camera.py", ROOT/"protocol.txt", HERE/"outer-field/registration.json",
           HERE/"shutter-visibility/thresholds.json", Path(clearance.imaging.__file__),
           clearance.imaging.fast_sharp.__globals__["ROOT"]/"scene_avx2_gather.cpp"]
    state=dict(files={str(p):digest(p) for p in files}, frames={r["key"]:ids for r,ids in jobs})
    if (ROOT/"registration.json").exists() and read(ROOT/"registration.json") != state:
        raise ValueError("Registered optical comparison changed")
    save_json(ROOT/"registration.json", state)


def generate():
    jobs = design()
    register(jobs)
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as workers:
        list(workers.map(route_job, jobs))
    ref = rows(HERE/"shutter-visibility/development_validation-frames.csv")
    key = lambda r:(r["family"],r["route"],r["frame"])
    output = [row for r,ids in jobs for row in rows(ROOT/"routes"/r["key"]/"frames.csv")]
    by = {key(r):r for r in output}
    if set(by) != {key(r) for r in ref} or len(by)!=len(output):
        raise ValueError("Exterior frames do not match the registered roster")
    write_rows(ROOT/"optical-frames.csv",output)
    results=[]
    for group, part in subsets(ref).items():
        keys=[key(r) for r in part]
        for base,new in (("replicate","true_ring"),("reflect","true_ring"),("replicate","reflect")):
            scores=[{k:float(by[k][label]) for k in keys} for label in (base,new)]
            result=compare(*scores)
            families=sorted({k[0] for k in keys})
            for label in ("outside_fraction","beyond24_fraction","behind_fraction"):
                result[label]=np.mean([np.mean([float(by[k][label]) for k in keys if k[0]==f]) for f in families])
            results.append(dict(group=group,base=base,new=new,**result))
    write_rows(ROOT/"optical-gains.csv",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("smoke","generate"))
    if parser.parse_args().phase=="smoke":
        r,ids=design()[0]
        # Independent output directory, never treated as a finished full route.
        ROOT=ROOT/"smoke"
        route_job((r,ids[:2]))
    else:
        generate()
