"""Draft an independent, balanced recording design. Inspect and freeze before running study.py."""

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--allocation-seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    base = json.loads((HERE / "design.json").read_text())
    prior = {item["seed"] for item in base["pairs"]}
    seeds = range(args.start_seed, args.start_seed + args.pairs)
    if set(seeds) & prior:
        parser.error("Requested seeds overlap the study's pilot")
    randomizer = random.Random(args.allocation_seed)
    # Balanced blocks provide all surface × maneuver combinations once per nine paired seeds.
    cells = []
    while len(cells) < args.pairs:
        block = [(s, m) for s in ("flat", "wave", "uneven") for m in ("turn", "braking", "lateral")]
        randomizer.shuffle(block)
        cells.extend(block)
    rows = []
    for seed, (surface, motion) in zip(seeds, cells, strict=False):
        onset_ticks = randomizer.randint(105, 215)
        initial = round(randomizer.uniform(0.38, 0.56), 3)
        if motion == "braking":
            amplitude = round(randomizer.uniform(0.025, 0.085), 3)
        elif motion == "turn":
            amplitude = round(randomizer.choice((-1, 1)) * randomizer.uniform(0.40, 0.57), 3)
        else:
            amplitude = round(randomizer.choice((-1, 1)) * randomizer.uniform(0.23, 0.34), 3)
        rows.append(
            {
                "seed": seed,
                "surface": surface,
                "maneuver": motion,
                "onset_s": onset_ticks / 50,
                "initial_vx": initial,
                "amplitude": amplitude,
            }
        )
    spec = base | {
        "scope": "Independent candidate design for Isaac Sim 5.1 CPU. Freeze models, sample size, estimands and clocks before score access.",
        "allocation_seed": args.allocation_seed,
        "pairs": rows,
    }
    with args.output.open("x") as out:
        json.dump(spec, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
