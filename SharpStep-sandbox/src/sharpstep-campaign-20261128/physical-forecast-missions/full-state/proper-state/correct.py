"""Replay the registered full-state procedure with verified contact-enum inputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import run_state as full


def execute(stage):
    subprocess.run(["sha256sum", "--quiet", "-c", "design.sha256"], cwd=here, check=True)
    full.HERE = here
    reader = full.original.zarr_array
    seen = set()

    def read_enum(archive, key):
        if key.endswith("_FOOT_contact"):
            enum = reader(archive, key.removesuffix("_contact") + "_state").reshape(-1)
            if not np.isin(enum, [0, 1, 2]).all():
                raise ValueError(f"Undocumented code in {key}")
            seen.add(key)
            return np.column_stack((enum == 1, enum == 2))
        return reader(archive, key)

    full.original.zarr_array = read_enum
    if stage == "freeze":
        split = json.loads((here.parents[1] / "frozen.json").read_text())
        full.freeze(split)
    else:
        subprocess.run(["sha256sum", "--quiet", "-c", "fit.sha256"], cwd=here, check=True)
        full.evaluate()
    assert len(seen) == 4


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    execute(parser.parse_args().stage)
