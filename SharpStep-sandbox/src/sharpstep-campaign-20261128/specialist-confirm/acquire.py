"""Use the earlier verified native capture mechanics with new seeds and a separate scratch lane."""
import importlib.util
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("native_compact_acquisition", here.parent / "compact-confirm/acquire.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
native.HERE = here
native.DESIGN = here / "design.json"
native.CORES = ("0,1", "8,9", "16,17", "20,21", "22,23")


def allowed(limit):
    if limit <= 90:
        return True
    return limit in json.loads((here / "enrollment.json").read_text())["authorized_totals"]


if __name__ == "__main__":
    clips = native.motions.read(native.DESIGN)["clips"]
    if sys.argv[1] == "one":
        by_id = {s["clip_id"]: s for s in clips}
        native.record(by_id[sys.argv[2]], int(sys.argv[3]) + 30)
    else:
        limit = int(sys.argv[1])
        assert 0 < limit <= len(clips) and limit % 15 == 0 and allowed(limit)
        subprocess.run(["sha256sum", "--quiet", "-c", "acquisition.sha256"], cwd=here, check=True)
        with ThreadPoolExecutor(len(native.CORES)) as pool:
            errors = sum(pool.map(native.run_lane, [(clips[:limit], i) for i in range(len(native.CORES))]), [])
        if errors:
            raise RuntimeError(f"Incomplete assigned native outcomes {errors}")
