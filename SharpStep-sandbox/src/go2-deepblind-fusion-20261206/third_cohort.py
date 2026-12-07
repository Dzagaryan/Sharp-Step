"""Fresh primary routes to score decisions from the third search, with the original acquisition law."""
import os
from pathlib import Path
import sys
import traceback
from study_data import HERE
from confirmation_data import design,build
from next_cohort import labels
from data import read
from independent_checks import main as stream_checks
import acquisition as ac
import reversal

ROOT=HERE/"prospective-3"
def run():
    ROOT.mkdir(exist_ok=True)
    spec,rows=design(ROOT,1496206,24)
    for key in ("seed","scene"):
        previous={r[key] for name in ("prospective-1","prospective-2","maneuvers","rare-returns") for r in read(HERE/name/"routes.json")}
        assert not previous.intersection(r[key] for r in rows)
    if sys.argv[1]=="design":return
    ac.HERE=ROOT;ac.__file__=str(Path(__file__).resolve())
    ac.lane((7,spec))
    build(ROOT,rows);labels(ROOT);stream_checks(ROOT.name)
if __name__=="__main__":
    if sys.argv[1]=="one":
        reversal.DEST=ROOT
        try:reversal.continuous_capture(sys.argv[2],Path(sys.argv[3]))
        except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    run()
