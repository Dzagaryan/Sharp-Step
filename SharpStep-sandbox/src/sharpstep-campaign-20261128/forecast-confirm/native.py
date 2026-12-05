"""Run the same two-pipe 200 Hz Go2 recorder with this registered design."""
import importlib.util
import os
from pathlib import Path
import sys
import traceback

H=Path(__file__).resolve().parent
source=H.parents[1]/"north-star-fast-turn-preview-physics-dev-v1/native.py"
spec=importlib.util.spec_from_file_location("original_packet_recorder",source)
native=importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
native.ROOT=H
if __name__=="__main__":
    try:
        native.run(sys.argv[1],Path(sys.argv[2]))
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
