"""Replay the three direct command sources and the camera trajectory on each new solution-calibration model."""
import time

from choice_train import Samples, get_donors
from detail_audit import counterfactuals
from screen import configure
from selection import digest
from solution_calibration import SolutionCalibration, RECIPES
from solution_calibration_study import ROOT
from study_data import HERE, save_json
from data import read
import shutter_signal_replay as replay


def main():
    configure()
    protocol = ROOT/'signals-protocol.txt'
    deps = [protocol, HERE/'solution_calibration_signals.py', HERE/'shutter_signal_replay.py',
            replay.ROOT/'protocol.txt', ROOT/'design.json', HERE/'groups/thresholds.json']
    design = {str(f.relative_to(HERE)):digest(f) for f in deps}
    dest = ROOT/'signals-design.json'
    if dest.exists() and read(dest) != design:
        raise ValueError('Direct input comparison changed')
    if not dest.exists():
        save_json(dest,design)
    data = Samples('validation')
    late, paths = counterfactuals(data)
    commands = get_donors(data)
    for name in RECIPES:
        while not (ROOT/'scores'/name/'full.csv').is_file():
            time.sleep(20)
        replay.register(ROOT.name,name)
        if not (replay.ROOT/name/'interaction.csv').is_file():
            replay.assess(data,ROOT.name,SolutionCalibration,name,late,paths,commands)
            replay.summarize(name)
        print(name,'checked',flush=True)


if __name__=='__main__':
    main()
