from pathlib import Path
import importlib.util
import os
import sys
import traceback
HERE=Path(__file__).resolve().parent
f=HERE.parent/'low-level-actuator/native.py'
mod=importlib.util.spec_from_file_location('actuator_recorder',f)
native=importlib.util.module_from_spec(mod);mod.loader.exec_module(native)
native.HERE=HERE
if __name__=='__main__':
    try: native.run(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
    except BaseException:traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
