"""Complete already-running confirmations and acquisition if their launcher exits."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from followup_jobs import ROOT, run, wait_for, publish

def running(*argv):
    for proc in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if (proc.parent/"cwd").resolve()!=ROOT:continue
            args=proc.read_bytes().decode().strip("\0").split("\0")
            if len(args)>=len(argv) and args[-len(argv):]==list(argv):return True
        except (FileNotFoundError,PermissionError,UnicodeDecodeError,ProcessLookupError):
            continue
    return False

def previous(pid,marker):
    try:
        return marker.encode() in (Path("/proc")/str(pid)/"cmdline").read_bytes()
    except (FileNotFoundError,ProcessLookupError):return False

def first_interventions():
    wait_for(lambda:not previous(2203023,"confirmation-interventions.log") and not running("confirm.py","interventions"))
    gains=ROOT/"confirmation/gains.csv"
    with gains.open() as f:
        complete={r["condition"] for r in csv.DictReader(f) if r["comparison"]=="intervention_vs_native" and r["group"]=="strong"}
    if len(complete)!=10:
        run("confirmation-interventions.log","confirm.py","interventions")
        run("confirmation-stats.log","confirm_stats.py")
    publish()

def first_switch():
    out=ROOT/"switches/prospective-1/gains.csv"
    wait_for(lambda:not running("switch_test.py","prospective-1"))
    if not out.is_file():
        run("switches-1.log","switch_test.py","prospective-1")
    publish()

def old_weights():
    wait_for(lambda:not running("legacy_benchmark.py"))
    if not (ROOT/"historical-comparison/models.csv").is_file():run("historical-comparison/score.log","legacy_benchmark.py")
    publish()

def acquisition():
    pop=ROOT/"rare-returns/population.json"
    wait_for(lambda:pop.is_file() or (not running("rare_returns.py","generate") and not previous(2215820,"rare_returns.py generate")))
    if not pop.is_file():run("rare-returns/acquisition.log","rare_returns.py","generate")
    run("rare-returns/series-1.log","rare_score.py","1")
    publish()
    wait_for(lambda:(ROOT/"round3/search-decision.json").is_file())
    if not json.loads((ROOT/"round3/search-decision.json").read_text())["candidates_meeting_all_targets"]:
        audited=ROOT/"prospective-3/cohort-check.json"
        wait_for(lambda:audited.is_file() or (not previous(2247685,"third_cohort.py generate") and not running("third_cohort.py","generate")))
        if not audited.is_file():run("round3/acquisition.log","third_cohort.py","generate")
    wait_for(lambda:(ROOT/"round2/freeze.json").is_file())
    run("rare-returns/series-2.log","rare_score.py","2")
    publish()

if __name__=="__main__":
    with ThreadPoolExecutor(4) as pool:
        futures=[pool.submit(task) for task in (first_interventions,first_switch,old_weights,acquisition)]
        for future in futures:future.result()
