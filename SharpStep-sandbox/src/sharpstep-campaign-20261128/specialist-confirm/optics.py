"""Use precisely the previous finite-pixel sensor model on the independent native runs."""
import importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import sys

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("compact_optics", here.parent / "compact-confirm/optics.py")
optics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(optics)
optics.HERE = here
optics.DESIGN = json.loads((here / "design.json").read_text())
cores = (24, 25, 26, 27, 28, 29)


def render(assignment):
    optics.render(assignment)


if __name__ == "__main__":
    limit = int(sys.argv[1])
    assert limit >= 15 and limit % 15 == 0 and (limit <= 90 or
        limit in json.loads((here / "enrollment.json").read_text())["authorized_totals"])
    jobs = [(s, cores[i % len(cores)]) for i, s in enumerate(optics.DESIGN["clips"][:limit])]
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(render, jobs))
