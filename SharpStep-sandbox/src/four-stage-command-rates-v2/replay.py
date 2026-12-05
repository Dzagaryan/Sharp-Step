"""Interleaved full-RGB replay of the frozen command model and four sensor controls."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OPTICS = HERE.parent / "four-stage-rates-optics-v1"
MODEL = HERE.parent / "four-stage-command-model-v2"
sys.path[:0] = [str(OPTICS), str(MODEL)]
from models import CommandModel, command_source
from run import Profile, choose_ms, project_refs, psnr, rectify, restore, track
from gyro import PhysicalGyroPredictor, physical_gyro_batch
from streams import wait_until
from summary import interval

CONFIGS = [(200,200,200,0,0), (50,50,50,0,0), (10,200,200,0,0),
           (200,20,200,0,0), (200,200,10,0,0), (10,20,10,20,1)]
ARMS = ["A", "B_gyro", "V_gyro", "B_shared", "V_shared"]
METRICS = ["p95_ms", "psnr", "crop", "epe", "retention"]


class Forecast:
    def __init__(self, route):
        self.issued = command_source(route)
        self.commands = CommandModel("mlp30")
        self.gyro = PhysicalGyroPredictor(route)

    def estimate(self, arm, cut, center, profile):
        cut, center = np.asarray([cut]), np.asarray([center])
        if arm == "A":
            return self.commands.batch(self.issued, cut, center)[0], cut[0], False
        if arm.endswith("_gyro"):
            y, ready, timeout = self.gyro.batch(arm[0], cut, center, profile)
        else:
            stream = self.gyro.source(profile)
            ready, timeout = wait_until(stream, cut) if arm[0] == "V" else (cut, [False])
            base = self.commands.batch(self.issued, ready, center)
            y = physical_gyro_batch("B", ready, center, stream, baseline=base)
        return y[0], ready[0], bool(timeout[0])


def observe(head, arm, profile, data, k):
    t = data["time"][k]
    begin = perf_counter_ns()
    pre = head.estimate(arm.replace("V_", "B_"), t-1/30, t, profile)[0]
    exp = choose_ms(pre)
    prepare = (perf_counter_ns()-begin)/1e6
    half = (exp+8)/2
    close = t+half/1000
    raw = data[f"raw{exp}"][k]
    begin = perf_counter_ns()
    y, ready, timeout = head.estimate(arm, close, t, profile)
    geom, dx, dy = rectify(raw, y)
    rgb = restore(geom, dx, dy, exp)
    encoded = rgb.tobytes()
    work = (perf_counter_ns()-begin)/1e6
    wait = max(0., (ready-close)*1000)
    return rgb, encoded, dict(exposure=exp, pre_ms=prepare, pre_late=prepare>1000/30-half,
                              wait_ms=wait, timeout=timeout, post_ms=work, total_ms=half+wait+work)


def one(route, profile, data, refs, head, writer, rng, tag, archive):
    for arm in ARMS:
        observe(head, arm, profile, data, 0)
    per_arm = {a:[] for a in ARMS}
    quality = {}
    for rep in range(2):
        pixels = {a:[] for a in ARMS}
        dbs = {a:[] for a in ARMS}
        digests = {a:hashlib.sha256() for a in ARMS}
        for k, frame in enumerate(data["frame_id"]):
            for arm in rng.permutation(ARMS):
                rgb, encoded, row = observe(head, arm, profile, data, k)
                writer.writerow(dict(route=route, profile=tag, rep=rep, frame=frame, arm=arm, **row))
                per_arm[arm].append(row)
                digests[arm].update(encoded)
                if rep == 0:
                    pixels[arm].append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
                    dbs[arm].append(psnr(rgb, data["sharp"][k]))
        for arm in ARMS:
            sha = digests[arm].hexdigest()
            if rep:
                assert sha == quality[arm]["sha256"]
                continue
            if arm == "A":
                assert sha == archive["mlp30"]["adaptive"]["sha256"]
            if arm == "B_gyro" and profile == Profile():
                assert sha == archive["Bgyro"]["adaptive"]["sha256"]
            tracks = [track(pixels[arm][s:s+12], g) for s,g in zip((0,12),refs,strict=True)]
            n = sum(w["n"] for w in tracks)
            db, crop = np.mean(dbs[arm], axis=0)
            quality[arm] = dict(psnr=db, crop=crop, n=n, sha256=sha,
                               epe=sum(w["epe_sum"] for w in tracks)/n if n else None,
                               retention=100*sum(w["retained"] for w in tracks)/n if n else None)
    for arm, samples in per_arm.items():
        quality[arm].update(p95_ms=float(np.percentile([r["total_ms"] for r in samples],95)),
            late=sum(bool(r["pre_late"]) for r in samples), timeout=sum(r["timeout"] for r in samples)//2)
    return quality


def main():
    os.sched_setaffinity(0, {25})
    cv2.setNumThreads(1)
    archive = json.loads((MODEL/"TEST.json").read_text())["route_image"]
    decision = json.loads((MODEL/"validation-decision.json").read_text())
    assert decision["passed"] and hashlib.sha256((MODEL/"mlp30.npz").read_bytes()).hexdigest() == decision["sha256"]
    rows = {}
    with (HERE/"frames.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames="route profile rep frame arm exposure pre_ms pre_late wait_ms timeout post_ms total_ms".split())
        writer.writeheader()
        for route in range(51,61):
            head = Forecast(route)
            rng = np.random.default_rng(4271+route)
            with np.load(OPTICS/"acquisitions"/f"{route}.npz") as source:
                data = dict(source)
            refs = project_refs(data)
            for ix in rng.permutation(len(CONFIGS)):
                cfg = CONFIGS[ix]
                tag = "-".join(map(str,cfg))
                row = one(route, Profile(*cfg), data, refs, head, writer, rng, tag, archive[str(route)])
                rows.setdefault(tag,{})[str(route)] = row
            print(route, flush=True)
    pairs = {}
    for tag, routes in rows.items():
        paired = {}
        for arm in ARMS[1:]:
            effects = {}
            for m in METRICS:
                sign = -1 if m=="p95_ms" else 1
                effects[m] = interval([sign*(r["A"][m]-r[arm][m]) for r in routes.values() if r["A"][m] is not None])
            late = sum(r[a]["late"] for r in routes.values() for a in ("A",arm))
            checks = dict(speed=effects["p95_ms"]["lo"]>=5 and late==0,
                          psnr=effects["psnr"]["lo"]>=-.1, crop=effects["crop"]["lo"]>=-.1,
                          epe=effects["epe"]["hi"]<=.02, retention=effects["retention"]["lo"]>=-3)
            paired[arm] = dict(effects=effects, passed=checks, joint=all(checks.values()), pre_late=late,
                               timeouts=sum(r[arm]["timeout"] for r in routes.values()))
        pairs[tag] = paired
    (HERE/"results.json").write_text(json.dumps(dict(pairs=pairs, routes=rows),allow_nan=False,indent=1)+"\n")


if __name__ == "__main__":
    main()
