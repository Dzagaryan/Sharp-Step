"""Inject one 75 ms stall only in the revision worker to exercise its late-work guard."""
from pathlib import Path
import json
import sys
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'progressive'))
import pipeline as experiment
original=experiment.revise

def delayed(*args):
    sys.path.insert(0,args[-2])
    from camera_residual import CameraResidual
    process=CameraResidual.process;calls=0
    def perturb(self,*values):
        nonlocal calls
        calls+=1
        if calls==3:time.sleep(.075)
        return process(self,*values)
    CameraResidual.process=perturb
    original(*args)

def main():
    experiment.HERE=HERE;experiment.revise=delayed
    (HERE/'design.json').write_text(json.dumps(dict(development=['0001'],starts=[38],modes=['base1','base2','progressive'])))
    experiment.main('development')
    rec=json.loads((HERE/'development/0001/38-progressive.json').read_text())
    bases=[v for v in rec['logs'] if v['slot']==0];miss=rec['skipped_revisions'];valid={v['i'] for v in rec['logs'] if v['slot']==1}
    assert [v['i'] for v in bases]==list(range(12)) and len(miss)>=1 and not valid&{v['i'] for v in miss}
    lag=next(v for v in miss if v['i']==2)
    assert bases[3]['feature']<lag['done'] and all((v['fid'],v['slot'])<=(w['fid'],w['slot']) for v,w in zip(rec['motor'],rec['motor'][1:]))
    out=dict(injected_ms=75,input_frame=2,base_frames=12,revision_frames=len(valid),discarded=miss,next_base_was_already_published_by_ms=(lag['done']-bases[3]['feature'])*1e-6,
        all_received_command_ids_monotone=True,joint_packets=len(rec['motor']))
    (HERE/'results.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
