"""Verify deployed coefficient estimation against the complete validation cohort."""
import time
from candidate_quality import audit
from choice_train import Samples
from frame_adaptation import PROGRAMS
from frame_adaptation_restore import FrameRestorer
from frame_adaptation_study import ROOT
from followup_jobs import publish
from screen import configure

if __name__=='__main__':
    configure()
    data=Samples('validation')
    for mode in PROGRAMS:
        while not (ROOT/'events'/(mode+'.csv')).exists():
            time.sleep(20)
        audit(data,mode,ROOT,FrameRestorer,inference_weights=False)
        publish()
