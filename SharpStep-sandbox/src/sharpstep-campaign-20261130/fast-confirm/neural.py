from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"fast-restoration"))
from validate import e
e.stage_waits=lambda source:True

if __name__=="__main__":
    clips=json.loads((here/"design.json").read_text())["clips"]
    choice={int(k):v for k,v in json.loads((here/"methods.json").read_text())["settings"]["841135"].items()}
    cores=(2,6,10,14)
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(e.lane,[(here,here/"evaluation",clips[i::len(cores)],841135,choice,c) for i,c in enumerate(cores)]))
