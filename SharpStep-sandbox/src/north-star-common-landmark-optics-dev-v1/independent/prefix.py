"""Distinguish native packet availability from last image differences under matched noise."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from measure import BOARD, NAT, HERE, BRANCHES, load_route, read


def signatures(route, lock, include_target):
    out = []
    for channel, (t, values) in route["channels"].items():
        if include_target or channel != "target":
            out.append(values[t <= lock+1e-10].tobytes())
    return tuple(out)


def main(dest):
    output = {}
    ambiguity = read(HERE / "ambiguity.json")
    for family in ambiguity:
        routes = [load_route(f"{family}-{branch}") for branch in BRANCHES]
        membership = {}
        for frame in (47, 48, 49, 50, 51):
            lock = routes[0]["frames"][frame]["lock_s"]
            values = {}
            rows = [r for r in ambiguity[family]["rows"] if r["frame"] == frame]
            for kind, target in (("S", False), ("S_plus_issued_12D", True)):
                by_prefix = {}
                for route, branch in zip(routes, BRANCHES, strict=True):
                    by_prefix.setdefault(signatures(route, lock, target), []).append(branch)
                groups = list(by_prefix.values())
                bounds = {}
                for row in rows:
                    b = 0.
                    for group in groups:
                        for i,j in itertools.combinations(group,2):
                            b += row["mean_W2_px192"][i+":"+j] / (3*(len(group)-1))
                    bounds[row["ms"]] = b
                values[kind] = dict(groups=groups, lower_bound_px192=bounds)
            membership[frame] = values
        rgb = []
        for scene, root, f in (("natural", NAT, 48), ("board", BOARD / "images", 0)):
            for mode in ["sharp"]+[m+str(e) for m in ("raw","photon") for e in (2,8,10,20)]:
                images = [np.load(root / r["name"] / (mode+".npy"), mmap_mode="r")[f].astype("i2") for r in routes]
                for (i,a), (j,b) in itertools.combinations(enumerate(images), 2):
                    delta = np.abs(a-b)
                    rgb.append(dict(scene=scene, mode=mode, pair=[BRANCHES[i],BRANCHES[j]],
                                    changed_pixels=int(np.any(delta, axis=2).sum()), max_code=int(delta.max()),
                                    mean_abs_code=float(delta.mean())))
        output[family] = dict(membership=membership, previous_frame_rgb=rgb)
    dest.write_text(json.dumps(output, indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "prefix.json")
    main(parser.parse_args().output)
