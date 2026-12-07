"""Audit full-frame metrics, matching examples and packet-to-pixels operation of latent exposure models."""
from time import sleep
from candidate_quality import audit
from choice_train import Samples
from followup_jobs import publish
from latent_restore import LatentRestorer
from latent_study import ROOT,PROGRAMS
from screen import configure
from study_data import ARMS


if __name__=='__main__':
    configure();data=Samples('validation')
    for program in PROGRAMS:
        while not all((ROOT/'scores'/program/(a+'.csv')).is_file() for a in ARMS):sleep(10)
        audit(data,program,ROOT,LatentRestorer)
    publish()
