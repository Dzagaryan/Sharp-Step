"""Paired, all-routes comparison of archived CFA five-frame inference modes."""
from pathlib import Path
import json
import sys
import numpy as np


HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent
sys.path.insert(0, str(TRAIN))
import select_and_report as stats


def values(row):
    tracks = row["tracks"]
    return [
        *row["rgb"]["db"], row["chroma_rmse"], row["first_frame_edge_rmse"],
        *[tracks[mode]["all"][field] for mode in ("standard", "gaussian") for field in ("epe", "ret")],
    ]


def main():
    route_source = TRAIN.parent / "fast-confirm"
    cases = json.loads((route_source / "design.json").read_text())["clips"]
    choice = json.loads((TRAIN / "selection.json").read_text())["compact"]
    groups = {name: {} for name in (choice, "five", "five_fixed")}
    window_count = 0
    for case in cases:
        key = case["clip_id"]
        window_ids = json.loads((route_source / "images" / key / "complete.json").read_text())["windows"]
        window_count += len(window_ids)
        for tag, root in ((choice, TRAIN / "scores/test/small"), ("five", TRAIN / "scores/test/five"),
                          ("five_fixed", HERE / "scores/test")):
            windows = []
            for start in window_ids:
                row = json.loads((root / key / f"{start}.json").read_text())
                assert row["route"] == key and row["start"] == start
                windows.append([values(row["results"][l][tag]) for l in stats.LEVELS])
            groups[tag][key] = np.mean(windows, axis=0)
    assert len(cases) == 60 and window_count == 120
    arrays = {tag: np.stack([rows[c["clip_id"]] for c in cases]) for tag, rows in groups.items()}
    out = {}
    for i, level in enumerate(stats.LEVELS):
        measures = {tag: bank[:, i] for tag, bank in arrays.items()}
        effects = {label: stats.compare(measures["five_fixed"], [measures[peer]], np.random.default_rng(85537))
                   for label, peer in (("vs_compact", choice), ("vs_stock", "five"))}
        out[level] = {"means": {tag: v.mean(axis=0).tolist() for tag, v in measures.items()}, "effects": effects}
    result = {"routes": len(cases), "windows": window_count, "metrics": stats.COLS, "levels": out}
    tmp = HERE / "results.tmp"
    tmp.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    tmp.replace(HERE / "results.json")


if __name__ == "__main__":
    main()
