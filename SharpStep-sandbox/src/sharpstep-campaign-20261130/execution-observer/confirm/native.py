from pathlib import Path
import importlib.util
import json
import os
import sys
import traceback
import numpy as np


HERE = Path(__file__).resolve().parent
src = HERE.parents[1]/'twist-forecast/native.py'
spec = importlib.util.spec_from_file_location('original_three_axis_physics',src)
physics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(physics)


class MotorArbiter(physics.Recorder):
    def __init__(self,packet,case):
        super().__init__(packet)
        self.case = case

    def steer_twist(self,t,default):
        requested = super().steer_twist(t,default)
        packet = self.case['packet']
        if not packet['apply_sim_s']-1e-9 <= t < packet['end_sim_s']-1e-9:
            return requested
        branch = self.case['branch']
        baseline = np.asarray(self.case['baseline'])
        if branch=='cancel' or (branch=='delayed' and t < packet['apply_sim_s']+.040-1e-9):
            return baseline.tolist()
        if branch=='half':
            return ((baseline+requested)*.5).tolist()
        return requested


def main():
    key,dest = sys.argv[1:3]
    rows = json.loads((HERE/'design.json').read_text())['clips']
    case = next(v for v in rows if v['clip_id']==key)
    physics.HERE = HERE
    physics.Recorder = lambda packet: MotorArbiter(packet,case)
    physics.run(key,Path(dest))


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
