"""Run finite dependent jobs after their required models have finished."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent

def wait_for(predicate):
    while not predicate():
        time.sleep(20)

def run(log,*args,allow=()):
    print("Starting", *args, flush=True)
    with (ROOT/log).open("a") as out:
        p=subprocess.run([sys.executable,"-Bu",*args],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
    if p.returncode and p.returncode not in allow:
        raise RuntimeError(f"{args} exited {p.returncode}. See {log}")
    return p.returncode

def publish():
    run("publish-update.log","publish.py")

def second():
    run("round2/screen.log","optical_screen.py","screen")
    run("round2/replication.log","round2_select.py","replicate")
    run("round2/replication.log","round2_select.py","freeze")
    run("round2/oracle.log","optical_screen.py","oracle")
    for step in ("native","interventions"):
        for cohort in ("prospective-2","maneuvers"):
            run("round2/confirmation-"+step+".log","round2_confirm.py",cohort,step)
            run("round2/confirmation-stats.log","round2_confirm.py",cohort,"summarize")
            publish()

def third():
    wait_for(lambda:len(list((ROOT/"round2/fits").glob("*-6261201/done.json")))==100)
    if run("round3/decision.log","launch_next_series.py",allow=(3,)):
        return
    run("round3/screen.log","inverse_screen.py","screen")
    run("round3/replication.log","round3_select.py","replicate")
    wait_for(lambda:(ROOT/"round2/freeze.json").is_file())
    run("round3/replication.log","round3_select.py","freeze")
    wait_for(lambda:(ROOT/"prospective-3/cohort-check.json").is_file())
    for step in ("native","interventions"):
        run("round3/confirmation.log","round3_confirm.py",step)
        run("round3/confirmation.log","round3_confirm.py","summarize")
        publish()

def switches():
    wait_for(lambda:(ROOT/"round2/freeze.json").is_file())
    run("paired-plans/experiment.log","paired_plans.py","prospective-2")
    publish()
    wait_for(lambda:len(list((ROOT/"mixed-switches/fits").glob("*/done.json")))==3)
    run("mixed-switches/confirmation.log","switch_test.py","prospective-2","--series","1","--mixed")
    publish()

def final_sources():
    wait_for(lambda:(ROOT/"round3/prospective-3/gains.csv").is_file())
    run("round3/final-switches.log","final_switches.py")
    publish()

def matched_stats():
    wait_for(lambda:(ROOT/"matched-motion-validation/gains.csv").exists() and (ROOT/"matched-motion-validation/crossed-exposures-frames.csv").is_file())
    run("matched-motion-validation/statistics.log","paired_motion_stats.py")
    publish()

def family_repeats():
    wait_for(lambda:(ROOT/"paired-errors/effects.csv").is_file() and (ROOT/"consistent-exposures/validation-gains.csv").is_file())
    run("round3/family-replication.log","family_nominees.py","train")
    publish()

def pair_diagnostics():
    wait_for(lambda:(ROOT/"paired-errors/effects.csv").is_file())
    publish()
    wait_for(lambda:(ROOT/"cross-shutter/validation-gains.csv").is_file())
    run("shutter-supervision/replay.log","replay_campaign.py","--recipes","selfshutter__usr","crossshutter__usr")
    publish()

def innovation_groups():
    wait_for(lambda:(ROOT/"command-innovation/definition.json").is_file())
    for stage in (1,2,3):
        base=ROOT if stage==1 else ROOT/f"round{stage}"
        scores=base/("confirmation" if stage==1 else f"prospective-{stage}")
        wait_for(lambda:(base/"freeze.json").is_file())
        chosen=json.loads((base/"freeze.json").read_text())
        full=chosen["selected"]["full"]
        wait_for(lambda:all((scores/f"{full}-full-{seed}"/"no_plan.csv").is_file() for seed in chosen["seeds"]))
        run("command-innovation/scoring.log","command_innovation.py",str(stage))
        publish()

def unusual_maneuvers():
    run("innovation-maneuvers/selector.log","innovation_maneuvers.py","verify")
    wait_for(lambda:(ROOT/"prospective-3/cohort-check.json").is_file())
    run("innovation-maneuvers/acquisition.log","innovation_maneuvers.py","acquire")
    wait_for(lambda:(ROOT/"round2/freeze.json").is_file())
    run("innovation-maneuvers/scoring.log","innovation_maneuvers.py","score")
    publish()

def matched_budget_test():
    wait_for(lambda:(ROOT/"round3/prospective-3/families.csv").is_file())
    run("matched-budgets/test.log","matched_budgets.py","prospective-3")
    publish()

def supplemental():
    from concurrent.futures import ThreadPoolExecutor
    def paired_reports():
        wait_for(lambda:(ROOT/"crossed-exposures/validation-gains.csv").is_file())
        publish()
        wait_for(lambda:(ROOT/"consistent-exposures/validation-gains.csv").is_file())
        run("matched-exposures/replay.log","replay_campaign.py","--recipes","matched__usr","consistent__usr")
        publish()
    def timing():
        for stage,cohort in ((2,"prospective-2"),(3,"prospective-3")):
            wait_for(lambda:(ROOT/f"round{stage}"/cohort/"gains.csv").is_file())
            if not (ROOT/"latency"/f"series-{stage}"/"summary.csv").is_file():
                run(f"latency/series-{stage}.log","robot_latency.py",str(stage))
            publish()
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(task) for task in (paired_reports,timing)]
        for job in jobs:job.result()

if __name__=="__main__":
    options={"matched-budget-test":matched_budget_test,"unusual-maneuvers":unusual_maneuvers,"command-innovation":innovation_groups,"family-repeats":family_repeats,"pair-diagnostics":pair_diagnostics,"final-sources":final_sources,"matched-stats":matched_stats,"supplemental":supplemental,"second":second,"third":third,"switches":switches}
    p=argparse.ArgumentParser()
    p.add_argument("schedule",choices=options)
    options[p.parse_args().schedule]()
