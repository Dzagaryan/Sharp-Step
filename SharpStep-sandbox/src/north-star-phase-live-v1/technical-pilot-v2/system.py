"""Use the phase collector and the exact assigned design in an isolated output directory."""
import importlib.util
import os
from pathlib import Path
import sys
import traceback

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
spec=importlib.util.spec_from_file_location("phase_collector_under_test",here.parent/"system.py")
collector=importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)
collector.ROOT=here
if __name__=="__main__":
    try:
        collector.main()
    except Exception:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
