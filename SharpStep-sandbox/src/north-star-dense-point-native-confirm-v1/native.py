"""Подменяется только первое RGB-на­значение при сохранении живого готового потока."""
import importlib.util,os,sys,traceback
from pathlib import Path
from unittest.mock import patch
from selector_link import point,assigned
H=Path(__file__).resolve().parent
prev=H.parent/'north-star-ready-point-prospective-v1'
s=importlib.util.spec_from_file_location('frozen_prospective_native',prev/'native.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Camera(m.Camera):
    def __init__(self,d,route,arm,out):
        selector,tracker=arm.split('-')[1].split('_')
        super().__init__(d,route,'ready-'+tracker,out)
if __name__=='__main__':
    try:
        rid,arm,co=sys.argv[1:];which,tracker=arm.split('-')[1].split('_')
        with patch.object(point,'assign',assigned(which)),patch.object(m.m.base.ex,'ROOT',H),patch.object(m.m.base.ex,'Camera',Camera):m.m.base.ex.main(rid,arm,co)
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
