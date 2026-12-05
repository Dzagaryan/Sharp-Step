from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib.util
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("exact_joint_replay",HERE.parent/"deadline-optics/record.py")
m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.HERE=HERE
def one(i):
    m.one("test",f"{i:04d}")
if __name__=="__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one,range(3,61,5)))
