"""Use the frozen acquisition in every paced stream and the unchanged native deadline intervention."""
import importlib.util
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parent

def main():
    mode=sys.argv[1]
    source={"live":"north-star-acquisition-live-dev-v1","clock":"north-star-phase-edge-transfer-v1"}[mode]
    path=ROOT.parent/source/"system.py"
    spec=importlib.util.spec_from_file_location("frozen_acquisition_"+mode,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT=ROOT
    module.main()

if __name__=="__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush();sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush();sys.stderr.flush()
    os._exit(0)
