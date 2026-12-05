"""Decompose the finite two-exposure value on the existing acquisition."""
from collections import defaultdict
from pathlib import Path
import csv
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "sharpstep-campaign-20261128"
sys.path.insert(0, str(OLD / "fast-imu"))
import motion


def prefix(source):
    nets = defaultdict(dict)
    for spec in motion.read(source / "design.json")["clips"]:
        work = source / "physical" / spec["clip_id"]
        data = motion.load_streams(work / "physics/trajectory.npz", 0)
        first = spec.get("first_frame", 48)
        branches = nets[spec["family"]]
        for pos in (1, 2):
            center = (first + pos - .5) / 30
            cut = motion.cutoffs(np.array([center]), "pre")[0]
            arrived = []
            for field, stride, lag in (("imu", 1, 0), ("joints", 4, .020), ("contacts_n", 2, .005)):
                t = data["time_s"][::stride] + lag
                arrived.append(data[field][::stride][t <= cut + 1e-12])
            branches.setdefault(pos, []).append(arrived)
    return {fam: {pos: all(np.array_equal(a, b) for row in entries[1:]
                            for a, b in zip(entries[0], row))
                  for pos, entries in cols.items()} for fam, cols in nets.items()}


def calculate(phase, source):
    same = prefix(source)
    cells = defaultdict(list)
    with (OLD / "active-shutter/light" / (phase + ".csv")).open() as f:
        for rec in csv.DictReader(f):
            pos = int(rec["position"])
            if pos in (1, 2):
                cells[int(rec["light"]), pos, rec["family"]].append(
                    [float(rec["psnr8"]), float(rec["psnr20"])])
    out = {}
    for (light, pos, fam), quality in sorted(cells.items()):
        v = np.array(quality)
        assert v.shape == (3, 2)
        shared = v.mean(0).max()
        individual = v.max(1).mean()
        out.setdefault(f"{light}e-pos{pos}", []).append(dict(
            family=fam, same_sensor_history=same[fam][pos], gain_db=individual-shared,
            branches_choose8=int((v[:, 0] > v[:, 1]).sum())))
    brief = {}
    for name, fams in out.items():
        x = np.array([v["gain_db"] for v in fams])
        draws = np.random.default_rng(3816001).choice(x, (20000, len(x)))
        brief[name] = dict(mean_db=float(x.mean()), interval=np.quantile(draws.mean(1), [.025, .975]).tolist(),
                          differ=sum(0 < v["branches_choose8"] < 3 for v in fams),
                          identical_histories=sum(v["same_sensor_history"] for v in fams), n=len(x))
    return dict(summary=brief, families=out)


if __name__ == "__main__":
    result = {k: calculate(k, root) for k, root in (("train", motion.DEV), ("test", motion.TEST))}
    motion.write(HERE / "archived.json", result)
    print(result["test"]["summary"])
