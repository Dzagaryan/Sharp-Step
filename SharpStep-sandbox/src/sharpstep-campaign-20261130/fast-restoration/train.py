from pathlib import Path
import argparse
import importlib.util
from fast import HERE,FastRestore

s=importlib.util.spec_from_file_location("matched_training_loop",HERE.parent/"temporal-network/train.py")
ref=importlib.util.module_from_spec(s);s.loader.exec_module(ref)
ref.HERE=HERE;ref.Restore=FastRestore
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["rgb","video","motion","task"])
    p.add_argument("--seed",type=int,default=841135);p.add_argument("--threads",type=int,default=2)
    a=p.parse_args();ref.main(a.mode,a.seed,a.threads)
