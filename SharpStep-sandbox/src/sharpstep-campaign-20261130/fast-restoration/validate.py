from pathlib import Path
import argparse
import importlib.util
import sys
from fast import HERE,FastRestore,sequence

s=importlib.util.spec_from_file_location("full_frame_restoration_eval",HERE.parent/"temporal-network/evaluate.py")
e=importlib.util.module_from_spec(s);sys.modules[s.name]=e;s.loader.exec_module(e)
e.HERE=HERE;e.Restore=FastRestore;e.sequence=sequence
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cores",default="0,4,8,12");p.add_argument("--seed",default=841135,type=int)
    a=p.parse_args();e.main("val",a.seed,[int(v) for v in a.cores.split(",")])
