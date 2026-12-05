"""Изменяет только расписание допуска выбранного RGB у исходного сенсорного контроллера."""
import importlib.util
import os
from pathlib import Path
import sys
import traceback
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'north-star-moving-target-anticipation-dev-v1'
sys.path.insert(0,str(SRC))
sp=importlib.util.spec_from_file_location('fixed_risk_policy',SRC/'native.py')
trained=importlib.util.module_from_spec(sp);sp.loader.exec_module(trained)
engine=trained.engine;engine.ROOT=ROOT

class MotorFork(trained.PredictiveCamera):
    def __init__(self,d,route,arm,out):
        super().__init__(d,route,'S',out)
        if arm=='base':return
        f=route['probe'];k=next(k for k,ids in self.schedule.items() if f in ids)
        self.schedule[k].remove(f)
        if arm!='omit':
            dst=k+{'lag1':1,'lag2':2}[arm]
            self.schedule.setdefault(dst,[]).append(f);self.schedule[dst].sort()

engine.Camera=MotorFork
if __name__=='__main__':
    try:engine.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
