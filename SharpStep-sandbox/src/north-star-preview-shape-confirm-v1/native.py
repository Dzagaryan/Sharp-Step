"""Run the unchanged authenticated dual-pipe Go2 collector with this preregistered design."""
import importlib.util
import os
from pathlib import Path
import sys
import traceback
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('sealed_fast_turn_recorder',here.parent/'north-star-fast-turn-preview-physics-dev-v1/native.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
old.ROOT=here
if __name__=='__main__':
    try:
        old.run(sys.argv[1],Path(sys.argv[2]))
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
