"""Verify the RGB quality of the coefficient-supervised restorers, including the robot packet entry point."""
from time import sleep
from candidate_quality import audit
from choice_train import Samples
from followup_jobs import publish
from screen import configure
from study_data import ARMS
from teacher_restore import TeacherRestorer
from teacher_study import ROOT,PROGRAMS


if __name__=='__main__':
    configure()
    data=Samples('validation')
    for program in PROGRAMS:
        while not all((ROOT/'scores'/program/(arm+'.csv')).is_file() for arm in ARMS):
            sleep(10)
        audit(data,program,ROOT,TeacherRestorer)
    publish()
