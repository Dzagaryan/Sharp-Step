from pathlib import Path
import cProfile
import json
import os
import sys
import traceback
from unittest.mock import patch
import importlib.util

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("clock_recording",ROOT/"native.py")
native=importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
class Profiled(native.PreciseRecorder):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.prof=cProfile.Profile()
    def sample(self,t,pos,quat,gyro):
        if t==0:self.prof.enable()
        super().sample(t,pos,quat,gyro)
        if abs(t-3.48)<1e-8:self.prof.disable()
    def finish(self,*args,**kwargs):
        super().finish(*args,**kwargs)
        records=[]
        for stat in self.prof.getstats():
            code=stat.code
            if isinstance(code,str): origin="builtin";line=0;name=code
            else: origin=code.co_filename;line=code.co_firstlineno;name=code.co_name
            records.append(dict(source=origin,line=line,name=name,calls=stat.callcount,recursive=stat.reccallcount,
                                inclusive_s=stat.totaltime,self_s=stat.inlinetime))
        records.sort(key=lambda rec:-rec["self_s"])
        (self.out/"cpu-profile.json").write_text(json.dumps(records,indent=1)+"\n")
if __name__=="__main__":
    try:
        with patch.object(native,"PreciseRecorder",Profiled),patch.object(native,"ROOT",ROOT/"profile"):
            native.main()
    except BaseException:
        traceback.print_exc();sys.stderr.flush();sys.stdout.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
