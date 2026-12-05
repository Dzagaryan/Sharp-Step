"""Sensitivity to running marker detection on a motor tick that originally received no image."""
import json
from pathlib import Path

import numpy as np

from analyze import MATERIAL, ORIGINAL, HERE, PRIMARY, p95, read


def main():
    primary = read(HERE / "results.json")
    groups = {}
    for row in primary["rows"]:
        root = MATERIAL if row["cohort"] == "material" else ORIGINAL
        path = root / "cases" / row["case"]
        batch = read(path / "events.json")
        acts = batch["acts"]
        with np.load(path / "wall-clock.npz") as data:
            epoch = float(data["epoch"])
        c = (np.arange(len(batch["frames"])) + .5) / 30
        reads = np.array([f["noise"]["tone_ready_s"] for f in batch["frames"]])
        polls = np.array([a["poll_host"] for a in acts])
        stamps = np.array([a["applied_host"] for a in acts])
        selected = np.array([a["selected"] is not None for a in acts])
        ticks = np.maximum.accumulate(np.maximum(
            np.searchsorted(polls, np.maximum(epoch + c, reads)),
            np.searchsorted([a["sim"] for a in acts], c - 1e-10)))
        keep = np.r_[ticks[:-1] != ticks[1:], True]
        on_empty = ~selected[ticks] & keep
        work = stamps - polls
        group = groups.setdefault(f'{row["cohort"]}/{row["arm"]}',
                                  dict(on_empty=0, n=0, empty=[], used=[], frozen=[], median=[], upper=[]))
        group["on_empty"] += int(on_empty[:PRIMARY].sum())
        group["n"] += PRIMARY
        group["empty"].extend(1000 * work[~selected])
        group["used"].extend(1000 * work[selected])
        for kind, quantile in (("frozen", None), ("median", .5), ("upper", .95)):
            actual = stamps[ticks].copy()
            if quantile is not None:
                replacement = np.quantile(work[selected], quantile, method="higher")
                actual[on_empty] = polls[ticks[on_empty]] + np.maximum(work[ticks[on_empty]], replacement)
            age = 1000 * (actual - (epoch + c))
            age[~keep] = np.inf
            group[kind].extend(age[:PRIMARY])
    out = {}
    for key, g in groups.items():
        out[key] = dict(primary=g["n"], raw8_floor_on_previously_empty_polls=g["on_empty"],
            p50_poll_to_apply_ms={key: float(np.median(g[key])) for key in ("used","empty")},
            estimated_p95_ms={key:p95(g[key]) for key in ("frozen","median","upper")})
        assert out[key]["estimated_p95_ms"]["frozen"] == primary["pooled"][key]["variants"]["raw8"]["p95_ms"]["scheduled"]
    (HERE / "actor-cost.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
