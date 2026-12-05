"""Dispatch the unchanged complete physical camera or the independently driven brake clock."""
import importlib.util
import os
from pathlib import Path
import sys
import traceback
ROOT=Path(__file__).resolve().parent
def main():
    mode=sys.argv[1]
    path={"live":ROOT/"live.py","clock":ROOT.parent/"north-star-phase-edge-transfer-v1/system.py"}[mode]
    spec=importlib.util.spec_from_file_location("sealed_task_selected_"+mode,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.ROOT=ROOT
    module.main()
if __name__=="__main__":
    try:main()
    except BaseException:
        traceback.print_exc();sys.stderr.flush();sys.stdout.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
