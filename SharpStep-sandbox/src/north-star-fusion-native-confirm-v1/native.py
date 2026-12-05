"""Замороженные родной Photon/трекер/регулятор. Только ABI и выбранный fusion backend."""
import importlib.util,os,sys,traceback
from pathlib import Path
from unittest.mock import patch
from abi import backend
H=Path(__file__).resolve().parent
prev=H.parent/'north-star-ready-point-prospective-v1'
s=importlib.util.spec_from_file_location('frozen_native_confirmation',prev/'native.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
if __name__=='__main__':
    try:
        rid,arm,co=sys.argv[1:]
        with backend(arm),patch.object(m.m.base.ex,'ROOT',H),patch.object(m.m.base.ex,'Camera',m.Camera):m.m.base.ex.main(rid,arm,co)
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
