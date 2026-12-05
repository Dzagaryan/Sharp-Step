from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import cv2
import numpy as np
import torch

from measure import BASE, HERE, PROFILES, draw, linear, mean_adc, mosaic, net, predict, repeat_targets, risks, squared


def worker(args):
    jobs, core = args
    os.sched_setaffinity(0, {core})
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    parent = BASE / "cfa-camera-transfer"
    models = {fold: net(parent / "weights" / fold / "y.pt") for fold in ("train", "holdout")}
    means = {iso: mean_adc(iso) for iso in PROFILES}
    for mission, fold, serial, start in jobs:
        dest = HERE / "scores" / mission / f"{start}.json"
        if dest.exists():
            continue
        with np.load(parent / "data/test" / mission / f"{start}.npz") as source:
            ref = source["sharp"][:7]
        ideal = np.stack([mosaic(rgb) for rgb in ref])
        results = {}
        for iso in PROFILES:
            seed = np.random.SeedSequence([727191, serial, start, iso])
            streams = [np.random.default_rng(s) for s in seed.spawn(10)]
            codes = draw(ideal, iso, streams[0])
            methods = predict(codes, iso, models[fold])
            target_repeats = np.stack([linear(draw(ideal, iso, s)) for s in streams[1:9]])
            targets, corrections = repeat_targets(linear(codes), target_repeats, (1, 2, 4, 8))
            targets.update(latent=ideal, expected_adc=means[iso][ideal])
            rows = {}
            for name, rgb in methods.items():
                samples = np.stack([mosaic(frame) for frame in rgb])
                rows[name] = dict(sites=risks(samples, targets, corrections), full_mse=squared(rgb, ref))
            rows["input"] = dict(sites=risks(linear(codes), targets, corrections))
            # The ninth independent realization provides a finite-sample sanity check.
            hold = linear(draw(ideal, iso, streams[9]))
            agreement = {"out_of_sample_mean_error_dn255": float(np.mean(hold-means[iso][ideal])),
                         "expected_to_latent_mse": squared(ideal, means[iso][ideal]),
                         "raw_at_or_below_black_pct": float(100*np.mean(codes <= 240)),
                         "raw_at_white_pct": float(100*np.mean(codes == 4095))}
            results[iso] = {"methods": rows, "noise": agreement}
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(results, allow_nan=False) + "\n")
        tmp.replace(dest)
        print(mission, start, flush=True)


if __name__ == "__main__":
    design = json.loads((BASE / "cfa-camera-transfer/design.json").read_text())
    missions = sorted(set(design["folds"]["train"]) | set(design["folds"]["holdout"]))
    jobs = [(m, "train" if m in design["folds"]["holdout"] else "holdout", i, s)
            for s in design["test"] for i, m in enumerate(missions)]
    cores = (24, 25, 26, 27)
    assert len(jobs) == 88
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(worker, [(jobs[i::len(cores)], c) for i, c in enumerate(cores)]))
