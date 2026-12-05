from pathlib import Path
import importlib.util
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("actor_capture",HERE.parent/"deadline-optics/record.py")
actor_capture=importlib.util.module_from_spec(s);s.loader.exec_module(actor_capture)
actor_capture.HERE=HERE
def one(i):
    actor_capture.one("test",f"{i:04d}")
if __name__=="__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one,range(2,61,5)))
