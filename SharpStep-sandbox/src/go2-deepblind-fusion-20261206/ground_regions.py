"""Localize fixed-weight changes in full-frame RGB error to the visible ground and its complement."""
import argparse
import csv
import numpy as np
import torch

from campaign_models import network, predict
from convergence_validation import compare, load_frames
from ground_optical_inputs import FloorInputs
from ground_optical_study import GroundOptics, SEED
from ground_plane import ROOT as PLANES
from ground_restore import floor_mask
from screen import configure
from selection import digest
from study_data import HERE, ARMS, save_json, write_rows
from data import read

ROOT = HERE / "ground-regions"
GROUND = HERE / "ground-optics"
REGIONS = ("floor", "elsewhere")
CONDITIONS = (*ARMS, "without_floor")
ADDITIONS = (("rgb", "path"), ("path", "path_commands"), ("path_commands", "full"),
             ("path_sensors", "full"), ("rgb", "full"), ("without_floor", "full"))


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def registration():
    lock = read(HERE / "round2/freeze.json")
    from campaign_models import folder
    baseline = lock["rgb_baseline_recipe"]
    ground = GROUND / "fits" / f"ground-full-{SEED}" / "best.pt"
    definition = dict(population="development_validation / all strong", seed=SEED, baseline=baseline,
                      floor_weights=digest(ground), rgb_weights=digest(folder(baseline, "rgb", SEED) / "best.pt"),
                      protocol=digest(ROOT / "protocol.txt"),
                      geometry=digest(PLANES / "development_validation/data.npz"),
                      roster=digest(PLANES / "development_validation/frames.csv"))
    path = ROOT / "registration.json"
    if path.exists() and read(path) != definition:
        raise ValueError("Floor-region registration changed")
    save_json(path, definition)
    return definition, ground


def measure_errors(prediction, target, visible):
    error = (prediction.clamp(0, 1).mul(255).round() - target.mul(255).round()).square()
    floor = (error * visible[:, None]).sum((1, 2, 3), dtype=torch.float64)
    all_pixels = error.sum((1, 2, 3), dtype=torch.float64)
    return torch.stack((floor, all_pixels - floor), 1).cpu().numpy()


def visibility_counts(logits, mask):
    decision = logits[:, 0] >= 0
    return torch.stack(((decision & mask).sum((1, 2)), (decision | mask).sum((1, 2)),
                        decision.sum((1, 2)), mask.sum((1, 2))), 1).cpu().numpy()


@torch.inference_mode()
def measure():
    configure()
    lock, weights = registration()
    model = GroundOptics().cuda().eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    baseline = network(lock["baseline"], "rgb", SEED)
    val = FloorInputs("development_validation")
    indexed = rows(PLANES / "development_validation/frames.csv")
    with np.load(PLANES / "development_validation/data.npz") as arrays:
        truth = {(r["route"], int(r["frame"])): plane for r, plane in zip(indexed, arrays["targets"], strict=True)}
    published = {t: load_frames(path) for t, path in (
        ("full", GROUND / "maneuver-validation/full.csv"), ("without_floor", GROUND / "interventions/without_floor.csv"))}
    roster = [(val.routes[i].r["family"], val.routes[i].r["key"], str(j)) for i, j in val.hard]
    if len(set(roster)) != 1155 or any(set(table) != set(roster) for table in published.values()):
        raise ValueError("Mismatched full-frame ground cohort")

    from collections import defaultdict
    by_route = defaultdict(list)
    for i, j in val.hard:
        by_route[i].append(j)
    for i, ids in by_route.items():
        route = val.routes[i].r
        dest = ROOT / "routes" / (route["key"] + ".csv")
        if dest.exists():
            continue
        records = []
        for off in range(0, len(ids), 2):
            chunk = ids[off:off+2]
            picks = [(i, j, 0, 0) for j in chunk]
            a, ref = val.batch(picks, "full")
            mask = torch.as_tensor(np.stack([floor_mask(val.data, i, j, truth[route["key"], j]) for j in chunk]), device=ref.device)
            pixels = mask.sum((1, 2)).tolist()
            for condition in (*CONDITIONS, "strong_rgb"):
                arm = condition if condition in ARMS else ("rgb" if condition == "strong_rgb" else "full")
                inputs = a if arm == "full" else val.batch(picks, arm)[0]
                if condition == "strong_rgb":
                    out = predict(lock["baseline"], baseline, inputs[:-1])
                    counts = [("", "", "", "")] * len(chunk)
                else:
                    out = model(*inputs, disable_floor=condition == "without_floor")
                    counts = visibility_counts(model.floor_logits, mask)
                err = measure_errors(out, ref, mask)
                h, w = mask.shape[-2:]
                for j, k, (on, off_floor), (overlap, union, predicted, actual) in zip(chunk, pixels, err, counts, strict=True):
                    total = (on + off_floor) / (3*h*w)
                    if condition in published and abs(total-published[condition][route["family"],route["key"],str(j)]) > .02:
                        raise ValueError(("Archived RGB MSE differs", route["key"], j, condition, total))
                    records.append(dict(family=route["family"],route=route["key"],frame=j,condition=condition,
                                        pixel_count=h*w,floor_pixels=k,sse_floor=int(on),sse_elsewhere=int(off_floor),mse=total,
                                        intersection=overlap,union=union,predicted_pixels=predicted,actual_pixels=actual))
        write_rows(dest, records)
        print(route["key"], len(ids), flush=True)


def summarize():
    population = [r for p in sorted((ROOT / "routes").glob("*.csv")) for r in rows(p)]
    by = {condition: {} for condition in (*CONDITIONS, "strong_rgb")}
    for row in population:
        k = row["family"], row["route"], row["frame"]
        data = by[row["condition"]]
        if k in data:
            raise ValueError(("Repeated frame", k))
        data[k] = row
    keys = sorted(by["full"])
    if len(keys) != 1155 or any(set(b) != set(keys) for b in by.values()):
        raise ValueError("Incomplete paired regional evaluation")
    families = sorted({k[0] for k in keys})
    family_indices = [[i for i,k in enumerate(keys) if k[0] == f] for f in families]
    draws = np.random.default_rng(126206).integers(len(families), size=(20000, len(families)))
    def reduce_families(vector):
        return np.array([vector[ids].mean(0) for ids in family_indices])
    def values(condition, field):
        return np.array([float(by[condition][k][field]) for k in keys])
    def interval(samples):
        return np.quantile(samples, [.025, .975])
    num_pixels = values("full","pixel_count")
    pixel_share = values("full","floor_pixels") / num_pixels
    effects = []
    for base,new in (*ADDITIONS, ("strong_rgb","full")):
        old = np.column_stack([values(base,"sse_"+r) / (3*num_pixels) for r in REGIONS])
        updated = np.column_stack([values(new,"sse_"+r) / (3*num_pixels) for r in REGIONS])
        original = reduce_families(old)
        trial = reduce_families(updated)
        base_mse = original.sum(1)
        ordinary = compare({k:float(by[base][k]["mse"]) for k in keys},{k:float(by[new][k]["mse"]) for k in keys})
        np.testing.assert_allclose(ordinary["gain"],100*(original.mean(0)-trial.mean(0)).sum()/base_mse.mean(),atol=1.e-10)
        fractions = (pixel_share, 1-pixel_share)
        for col, region in enumerate(REGIONS):
            delta = original[:,col] - trial[:,col]
            pp = 100*delta.mean()/base_mse.mean()
            lo,hi = interval(100*delta[draws].mean(1)/base_mse[draws].mean(1))
            coverage = reduce_families(fractions[col])
            effects.append(dict(base=base,new=new,region=region,frames=len(keys),families=len(families),
                                frames_with_region=int((fractions[col]>0).sum()),area_percent=100*coverage.mean(),
                                baseline_error_share_percent=100*original[:,col].mean()/base_mse.mean(),
                                contribution_pp=pp,low=lo,high=hi,whole_gain=ordinary["gain"],
                                whole_low=ordinary["low"],whole_high=ordinary["high"],mse_base=ordinary["mse_base"],mse_new=ordinary["mse_new"]))
        np.testing.assert_allclose(sum(r["contribution_pp"] for r in effects[-2:]), ordinary["gain"], atol=1.e-10)
    write_rows(ROOT/"contributions.csv", effects)
    quality = []
    for arm in ARMS:
        inter = values(arm,"intersection")
        union = values(arm,"union")
        for family,ids in zip(families, family_indices, strict=True):
            actual = values(arm,"actual_pixels")[ids].sum()
            pred = values(arm,"predicted_pixels")[ids].sum()
            quality.append(dict(condition=arm,family=family,frames=len(ids),iou=inter[ids].sum()/union[ids].sum(),
                                dice=2*inter[ids].sum()/(pred+actual)))
    write_rows(ROOT/"visibility.csv",quality)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("register","evaluate","summarize"))
    mode = p.parse_args().phase
    if mode == "register":
        registration()
    elif mode == "evaluate":
        measure()
        summarize()
        from followup_jobs import publish
        publish()
    else:
        summarize()
