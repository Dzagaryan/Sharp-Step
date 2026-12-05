"""Пауза приёма RGB. Далее симуляция, оптика и фактический актор исполняются на своей изменённой траектории."""
import importlib.util,os,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'north-star-moving-target-deadline-dev-v1'
sys.path.insert(0,str(PARENT))
s=importlib.util.spec_from_file_location('physical_moving_camera',PARENT/'native.py');parent=importlib.util.module_from_spec(s);s.loader.exec_module(parent)
class BurstCamera(parent.Camera):
    def __init__(self,d,route,arm,out):
        super().__init__(d,route,arm,out)
        if arm.startswith('gap'):
            forbidden=range(route['probe'],route['probe']+int(arm[3:]))
            for k,ids in self.schedule.items():
                self.schedule[k]=[i for i in ids if i not in forbidden]
parent.Camera=BurstCamera;parent.ROOT=ROOT
if __name__=='__main__':
    try: parent.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
