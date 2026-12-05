"""Collect registered pair(s) once both unchanged physical archives are finalized."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'north-star-wide-adc-servo-integration-dev-v1'


def finalized(root):
    return (root/'finished.txt').is_file() or (root/'end.txt').is_file()


def collect(item):
    route,arm,cpu,out,wait=item
    for name in ['S8',arm]:
        root=SRC/'cases'/f'{route}-{name}'
        while not finalized(root):
            if (root/'failed.txt').is_file():raise RuntimeError(f'Native case failed: {root.name}')
            if not wait:raise RuntimeError(f'Native case pending: {root.name}')
            time.sleep(2)
    os.sched_setaffinity(0,{cpu})
    output=out/'pairs'/f'{route}-S8-{arm}.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,str(HERE/'score_tracks.py'),route,'S8',arm,'--output',str(output)],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--include-extension',action='store_true');p.add_argument('--wait',action='store_true');p.add_argument('--out',type=Path,default=HERE);p.add_argument('--cpus',default='24')
    args=p.parse_args();design=json.loads((SRC/'design.json').read_text());cpus=[int(x) for x in args.cpus.split(',')]
    cases=[('anticipate-01','C8')]
    if args.include_extension:
        for route,_ in design['assignments']:
            for arm in design['arms']:
                if arm!='S8' and (route,arm) not in cases:cases.append((route,arm))
    with ProcessPoolExecutor(len(cpus)) as pool:
        list(pool.map(collect,[(s,a,cpus[i%len(cpus)],args.out.resolve(),args.wait) for i,(s,a) in enumerate(cases)]))
