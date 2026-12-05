"""One frozen development refit: only old TRAIN synthetic GO and archived DEV GO inputs."""

import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DEV = ROOT.parent / "north-star-edge-signal-v1"
read = lambda p: json.loads(p.read_text())
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    train = read(DEV / "training.json")
    archived = read(DEV / "evaluation.json")
    assert len(train) == 32 and len(archived) == 60
    training = [
        q["score"]
        for r in train
        for k, v in r["observations"].items()
        if k.endswith("/go")
        for q in v
    ]
    matched = []
    pure = []
    kind = {}
    for r in archived.values():
        if r["assignment"][-1] == "stop":
            # Includes all downstream frames of the previously missed route, including false alarms on green.
            matched.extend(q["score"] for q in r["frames_green"])
        else:
            pure.extend(q["score"] for q in r["frames_recorded"])
    assert [len(training), len(matched), len(pure)] == [4096, 3310, 612]
    maximum = max(max(training), max(matched), max(pure))
    threshold = max(3.0, 1.1 * maximum)

    def first(observations):
        return next(
            (
                q["i"]
                for q in observations
                if q["original"] == "stop" or q["score"] > threshold
            ),
            None,
        )

    cases = {}
    for name, r in archived.items():
        actual = first(r["frames_recorded"])
        negative = first(r["frames_green"])
        pos = next((p for p in r["frames_recorded"] if p["i"] == actual), None)
        cases[name] = dict(
            assignment=r["assignment"],
            old_first=r["first_baseline"],
            development_first=actual,
            green_first=negative,
            early_actual=pos is not None and not pos["red"],
        )
    pd = [c for c in cases.values() if c["assignment"][-1] == "stop"]
    go = [c for c in cases.values() if c["assignment"][-1] == "go"]
    summary = dict(
        stops=sum(
            c["development_first"] is not None and not c["early_actual"] for c in pd
        ),
        fixed_negative_false=sum(c["green_first"] is not None for c in pd),
        physical_go_false=sum(c["development_first"] is not None for c in go),
        early_positive_false=sum(c["early_actual"] for c in pd),
        prior48_preserved=sum(
            c["old_first"] is not None
            and c["development_first"] is not None
            and c["development_first"] <= c["old_first"]
            for c in pd
        ),
    )
    out = dict(
        schema="frozen-edge-dev-refit-v1",
        threshold=threshold,
        maximum_negative_score=maximum,
        threshold_rule="max(3.0,1.10*max(all negative development frame scores)); fire if score>threshold or original detector fires",
        development_sources={
            "synthetic_train_green": dict(
                routes=32,
                sequences=128,
                frames=len(training),
                max_score=max(training),
                sha256=digest(DEV / "training.json"),
            ),
            "previous_matched_postcue_go_and_shared_prefix": dict(
                sequences=54,
                frames=len(matched),
                max_score=max(matched),
                sha256=digest(DEV / "evaluation.json"),
            ),
            "previous_real_green": dict(
                sequences=6,
                frames=len(pure),
                max_score=max(pure),
                sha256=digest(DEV / "evaluation.json"),
            ),
        },
        dev_resubstitution=summary,
        immutable_comparison=dict(
            previous_threshold=read(DEV / "threshold.json")["threshold"],
            previous_gate=read(DEV / "evaluation-summary.json")[
                "go_for_new_engineering_pair"
            ],
        ),
    )
    (ROOT / "threshold.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    (ROOT / "development-recheck.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(threshold, summary)


if __name__ == "__main__":
    main()
