"""Replay all five calibrated scale models against frame-level MSE."""
import time
import argparse
from candidate_quality import audit
from calibrated_gate_restore import CalibratedRestorer
from gate_calibration import ROOT,RECIPE,FloatSamples
from followup_jobs import publish
from screen import configure

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--initialization',action='store_true')
    args=parser.parse_args()
    if args.initialization:
        from unit_gate_restore import UnitGateRestorer as restorer,ROOT,RECIPE
    else:
        restorer=CalibratedRestorer
    configure()
    while not (ROOT/'event-contrasts.csv').exists():
        time.sleep(10)
    audit(FloatSamples('validation',None),RECIPE,ROOT,restorer,inference_weights=False)
    publish()
