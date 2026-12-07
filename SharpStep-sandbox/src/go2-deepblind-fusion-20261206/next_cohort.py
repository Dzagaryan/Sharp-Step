"""Fresh preregistered primary cohort for the next round, same acquisition design distribution."""
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from study_data import HERE,save_json
from confirmation_data import design,build
from data import read
from groups import observations,classify
import acquisition as ac
import reversal
from study_data import write_rows

def labels(root,role=None):
    rows=[v for r in read(root/"routes.json") if role is None or r["split"]==role for v in observations(r,list(range(150)))]
    write_rows(HERE/"groups"/((root.name if role is None else root.name+"-"+role)+".csv"),classify(rows,read(HERE/"groups/thresholds.json")))

def main():
    if sys.argv[1]=="one":
        dest=Path(sys.argv[3]);reversal.DEST=dest.parents[1]
        try:reversal.continuous_capture(sys.argv[2],dest)
        except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    root=HERE/"prospective-2";root.mkdir(exist_ok=True)
    spec,rows=design(root,1376206,24)
    used={r["seed"] for table in (HERE/"prospective-1/routes.json",HERE/"maneuvers/routes.json") for r in read(table)}
    assert not used.intersection(c["seed"] for c in spec)
    if sys.argv[1]=="design":return
    ac.HERE=root;ac.__file__=str(Path(__file__).resolve())
    # One simulator at a time while two training jobs share the GPU.
    ac.lane((5,spec))
    build(root,rows);labels(root)
if __name__=="__main__":main()
