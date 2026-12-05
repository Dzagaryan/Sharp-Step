"""Resume the same frozen scorer on disjoint missing windows in bounded batches."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import multiprocessing
import runpy


HERE = Path(__file__).resolve().parent


def scorer():
    return runpy.run_path(str(HERE/"score.py"), run_name="fixed_cfa_window_scorer")


def process(task):
    scorer()["run"](task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=24)
    args = parser.parse_args()
    missing = [(k, start, p) for k,start,p in scorer()["ev"].make_jobs("test")
               if not (HERE / "scores/test" / k / f"{start}.json").is_file()]
    cores = ((12,14),(13,15),(16,17),(24,25),(26,27),(28,29))
    jobs = missing[:args.windows]
    print(f"{len(missing)} still required; processing {len(jobs)} windows", flush=True)
    with ProcessPoolExecutor(len(cores), mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(process, [("test", jobs[i::len(cores)], c) for i,c in enumerate(cores)]))
