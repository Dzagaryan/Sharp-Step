"""Measure single-image discriminability under fresh physical shot/read noise."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

from measure import HERE, NAT, RUNS, BRANCHES, read
sys.path.insert(0, str(RUNS / "north-star-fast-turn-preview-optics-dev-v1"))
from imaging import geometry, PHYS, kernel, render, TileNoise, hash_rgb


def wilson(k, n):
    z = norm.ppf(.975)
    a = z*z/n
    p = k/n
    b = z*np.sqrt(p*(1-p)/n+a/(4*n))
    return [float((p+a/2-b)/(1+a)),float((p+a/2+b)/(1+a))]


def classify(templates, ms, family_index):
    dose = 1000*ms/8
    var = templates.mean(axis=0)/dose + 9/(dose*dose) + (1/255)**2/12
    # Remove the class-independent term in squared distance; differences are computed around the common mean.
    center = templates.mean(axis=0)
    diff = templates-center
    slopes = (2*diff / var).reshape(3,-1)
    offsets = (diff*diff / var).sum(axis=(1,2,3))
    confusion = np.zeros((3,3),int)
    camera = TileNoise(62481317,1000,"serial",pin=False)
    for branch, mean in enumerate(templates):
        for repeat in range(48):
            index = 10000000 + family_index*100000 + ms*1000 + branch*48 + repeat
            camera.prepare(index, ms)
            raw = camera.acquire(mean,index,ms)
            score = slopes @ (raw/255.-center).ravel() - offsets
            confusion[branch,np.argmax(score)] += 1
    camera.close()
    if ms == 2:
        assert np.array_equal(templates[0],templates[1]) and np.array_equal(templates[1],templates[2])
        np.testing.assert_array_equal(confusion[:,0],[48]*3)
    return dict(confusion=confusion.tolist(), accuracy=float(np.trace(confusion)/confusion.sum()),
                       by_branch_wilson={k:wilson(confusion[i,i],48) for i,k in enumerate(BRANCHES)},
                       max_expected_rgb8_change=float(255*np.ptp(templates, axis=0).max()),
                       rgb8_range_rms=float(255*np.sqrt(np.mean(np.ptp(templates,axis=0)**2))))


def measure_family(specs, family_index):
    positions = [geometry(PHYS, spec) for spec in specs]
    outputs = {}
    for ms in (2,8,20):
        means = []
        for spec, (pose, centers, _, _, view) in zip(specs, positions, strict=True):
            times, _ = render.quadrature(centers[48:49], ms, 48)
            p,r = pose(times[0])
            image = kernel(view,p,r)
            signed = read(NAT / spec["clip_id"] / "verification.json")["frames"][48]
            assert hash_rgb(image) == signed["exposures"][str(ms)]["linear"]
            means.append(image)
        templates = np.stack(means)
        outputs[ms] = classify(templates, ms, family_index)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "noise.json")
    dest = parser.parse_args().output
    design = read(PHYS / "design.json")["clips"]
    by_id = {s["clip_id"]:s for s in design}
    out = {}
    for i,family in enumerate(sorted({s["family"] for s in design})):
        out[family] = measure_family([by_id[f"{family}-{name}"] for name in BRANCHES],i)
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
