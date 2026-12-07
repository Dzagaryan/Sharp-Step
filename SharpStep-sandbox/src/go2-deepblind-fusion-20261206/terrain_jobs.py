"""Finish prior physical cohorts before starting the matched-terrain acquisition on the simulator."""
from concurrent.futures import ThreadPoolExecutor
from followup_jobs import ROOT,wait_for,run,publish
from matched_terrain_score import freeze,ready

def acquisition():
    wait_for(lambda:(ROOT/"innovation-maneuvers/cohort-check.json").is_file())
    run("matched-terrain/acquisition.log","matched_terrain.py","acquire")
def locking():
    wait_for(ready);freeze()
if __name__=="__main__":
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(acquisition);b=pool.submit(locking);a.result();b.result()
    run("matched-terrain/scoring.log","matched_terrain_score.py")
    publish()
