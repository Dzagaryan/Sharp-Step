"""Measure each assigned group after all three native streams have been flushed."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import time

from optics import ARMS, NATIVE, run


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--timeout",type=float,default=1200)
    args=parser.parse_args()
    dest=args.out.resolve()
    design=json.loads((NATIVE/"design.json").read_text())
    waiting={c["clip_id"] for c in design["clips"]}
    deadline=time.monotonic()+args.timeout
    active={}
    with ProcessPoolExecutor(args.jobs) as pool:
        while waiting or active:
            for route in sorted(waiting):
                if all((NATIVE/"cases"/f"{route}-{arm}"/"finished.txt").is_file() for arm in ARMS):
                    active[pool.submit(run,route,dest)]=route
                    waiting.remove(route)
            if active:
                done,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                for job in done:
                    route=active.pop(job)
                    job.result()
                    print(route,flush=True)
            else:
                time.sleep(2)
            if waiting and time.monotonic()>deadline:
                raise TimeoutError(f"Native records still missing for {sorted(waiting)}")


if __name__=="__main__":
    main()
