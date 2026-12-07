"""Summarize prespecified complete-seed contributions and stratified bootstrap differences."""
import argparse
import json
from pathlib import Path

import numpy as np
from restoration_gs import RUN


def read_results(split):
    combined = {}
    for group in ("internal","published"):
        folder = RUN / f"{split}-{group}"
        paths = sorted(folder.glob("*.json"))
        if len(paths)!=10:
            raise RuntimeError(f"Need 10 {group} reports, found {len(paths)}")
        for file in paths:
            row = json.loads(file.read_text())
            key = row["clip"]
            if key not in combined:
                combined[key] = row
                continue
            base = combined[key]["windows"]
            for a,b in zip(base,row["windows"],strict=True):
                for k in ("start_frame","near_detected","near_visible"):
                    if a[k]!=b[k]:
                        raise ValueError(f"Different geometric support for {key}")
                if a["scores"]["raw"]!=b["scores"]["raw"]:
                    raise ValueError(f"Different raw scores on {key}")
                a["scores"].update(b["scores"])
    return combined


def aggregate(row, arm, windows):
    scores = [row["windows"][w]["scores"][arm] for w in windows]
    near = sum(b["near_sharp_eligible"] for b in scores)
    error = sum(b["near_epe_sum"] for b in scores)
    tracks = sum(b["near_tracked"] for b in scores)
    return {"psnr_db":float(np.mean([b["psnr_db"] for b in scores])),
            "ssim":float(np.mean([b["ssim"] for b in scores])),
            "epe_px192":error/near if near else None,"retention":tracks/near if near else None,
            "eligible":near,"tracked":tracks}


def report_block(rows,windows):
    arms = sorted(set.intersection(*[set(r["windows"][w]["scores"]) for r in rows.values() for w in windows]))
    trajectories = {key:{arm:aggregate(r,arm,windows) for arm in arms} for key,r in rows.items()}
    stats = {}
    keys = ["psnr_db","ssim","epe_px192","retention"]
    for arm in arms:
        vals = [r[arm] for r in trajectories.values()]
        stats[arm] = {k:float(np.mean([v[k] for v in vals if v[k] is not None])) for k in keys}
        stats[arm]["near_eligible"] = sum(v["eligible"] for v in vals)
        stats[arm]["trajectories_with_near_support"] = sum(v["eligible"]>0 for v in vals)
    pairs = [("C",k) for k in arms if k not in ("C","oracle_pose","oracle_depth")]
    pairs += [(arm,"raw") for arm in ("rgb","shared_zero","S","body","deepblind") if arm in arms]
    pairs += [(arm,"C") for arm in ("oracle_pose","oracle_depth") if arm in arms]
    differences = {}
    for arm,ref in pairs:
        results = {}
        for k in keys:
            groups = {}
            for clip,r in rows.items():
                a,b = trajectories[clip][arm][k],trajectories[clip][ref][k]
                if a is not None and b is not None:
                    groups.setdefault(r["surface"],[]).append(a-b)
            batches = np.random.default_rng(94602)
            parts = [batches.choice(np.asarray(group),(4999,len(group))) for group in groups.values()]
            samples = np.concatenate(parts,axis=1).mean(1)
            values = np.concatenate(list(groups.values()))
            results[k] = {"delta":float(values.mean()),"ci95":np.quantile(samples,[.025,.975]).tolist(),
                          "paired_clips":len(values)}
        differences[f"{arm}-{ref}"] = results
    return dict(arms=stats,paired_differences=differences,per_trajectory=trajectories)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("validation","test"),default="validation")
    args = parser.parse_args()
    rows = read_results(args.split)
    result={"split":args.split,"unit":"seed/independent physical trajectory","windows_per_seed":3,
            "width_for_epe":192,"native_width":384, "all_windows":report_block(rows,[0,1,2]),
            "maneuver_window":report_block(rows,[1])}
    (RUN/f"{args.split}-summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["all_windows"]["arms"],indent=2))
