from pathlib import Path
import importlib.util
import os
import sys
import traceback

HERE=Path(__file__).resolve().parent
src=HERE.parents[2]/"north-star-fast-turn-preview-physics-dev-v1/native.py"
s=importlib.util.spec_from_file_location("native_packets",src)
native=importlib.util.module_from_spec(s)
s.loader.exec_module(native)
native.ROOT=HERE
if __name__=="__main__":
    try:
        native.run(sys.argv[1],Path(sys.argv[2]))
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
