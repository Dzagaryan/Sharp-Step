"""Check only terminal markers for both pre-existing physical acquisition queues."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent


def count(folder,marker):
    design=json.loads((folder/"design.json").read_text())
    cases=design["order"]
    return sum((folder/"cases"/"-".join(map(str,c))/marker).is_file() for c in cases),len(cases)


def status():
    disc=count(ROOT/"north-star-sustained-discovery-v1","load-after.txt")
    clock=count(ROOT/"north-star-sustained-action-clock-v1","end-utc.txt")
    assert disc[1]==50 and clock[1]==39
    return disc,clock


if __name__=="__main__":
    d,c=status()
    print(f"discovery {d[0]}/{d[1]}, action-clock {c[0]}/{c[1]}",flush=True)
    raise SystemExit(0 if d[0]==d[1] and c[0]==c[1] else 2)
