"""Replay the single-rounding models from native packets and report full-frame quality and latency."""
import time
from candidate_quality import audit
from campaign_models import network
from choice_cache import ANCHOR, SEED
from followup_jobs import publish
from screen import configure
from single_rounding import ROOT, RECIPE, FloatSamples
from single_rounding_restore import SingleRoundingRestorer


if __name__=='__main__':
    configure()
    while not (ROOT/'validation-gains.csv').is_file():
        time.sleep(20)
    data=FloatSamples('validation',network(ANCHOR,'rgb',SEED))
    audit(data,RECIPE,ROOT,SingleRoundingRestorer,inference_weights=False)
    publish()
