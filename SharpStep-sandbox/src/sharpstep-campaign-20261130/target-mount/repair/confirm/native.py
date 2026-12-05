from pathlib import Path
import importlib.util,sys,os,traceback
HERE=Path(__file__).resolve().parent
runs=next(p for p in HERE.parents if p.name=='runs')
mod=importlib.util.spec_from_file_location('recorder',(runs/'north-star-fast-turn-preview-physics-dev-v1/native.py'))
native=importlib.util.module_from_spec(mod);mod.loader.exec_module(native);native.ROOT=HERE
if __name__=='__main__':
    try:native.run(sys.argv[1],Path(sys.argv[2]))
    except BaseException:traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
