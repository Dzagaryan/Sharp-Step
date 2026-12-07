"""Measure restoration quality, latency and public packet replay for the two-context selector."""
import time
from candidate_quality import audit
from context_restore import ContextRestorer
from context_bound import run as verify_bound
from context_study import PairedSamples,ROOT,RECIPE
from screen import configure
from followup_jobs import publish

if __name__=='__main__':
    configure()
    while not (ROOT/'validation-gains.csv').exists():
        time.sleep(10)
    verify_bound()
    audit(PairedSamples('validation'),RECIPE,ROOT,ContextRestorer)
    publish()
