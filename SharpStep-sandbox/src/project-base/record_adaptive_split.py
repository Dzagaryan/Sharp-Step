"""Record a prescribed SharpStep split sequentially using the isolated local Isaac image."""

import argparse
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "adaptive_exposure_protocol.json"


def record(image: str, split: str, index: Path, frozen: Path | None) -> None:
    if split == "confirmation":
        if frozen is None:
            raise ValueError("Confirmation requires a frozen adaptive model")
        from adaptive_exposure import check_frozen

        check_frozen(frozen)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    spec = protocol["splits"][split]
    index.parent.mkdir(parents=True, exist_ok=True)
    if not index.exists():
        with index.open("x", encoding="utf-8") as stream:
            json.dump({}, stream)
    paths = json.loads(index.read_text(encoding="utf-8"))
    for group in spec:
        for seed in group["seeds"]:
            if str(seed) in paths:
                continue
            surface = group["surface"]
            label = f"adaptive-{split}-{surface}-{seed}"
            print(f"Recording {label} …", flush=True)
            result = subprocess.run(
                ["bash", str(ROOT / "run_exposure_recording.sh"), image, label,
                 str(group["repeats_per_profile"]), str(seed), "rough", surface],
                check=True, stdout=subprocess.PIPE, text=True,
            )
            lines = result.stdout.splitlines()
            if len(lines) != 2 or not lines[0].startswith("Запись в "):
                raise ValueError(f"Unexpected recorder output: {result.stdout}")
            paths[str(seed)] = lines[0].removeprefix("Запись в ")
            replacement = index.with_suffix(".tmp")
            replacement.write_text(json.dumps(paths, indent=2) + "\n", encoding="utf-8")
            replacement.replace(index)
            print(result.stdout, end="", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("split", choices=("calibration", "confirmation"))
    parser.add_argument("index", type=Path)
    parser.add_argument("--frozen", type=Path)
    record(**vars(parser.parse_args()))
