import json,os,time
from pathlib import Path
import evaluate
here=Path(__file__).resolve().parent
cohort=evaluate.COHORT
d=evaluate.D
plan=d['assignments']
if cohort=='technical-repeat':
    while not (here/'technical-repeat.json').is_file():time.sleep(3)
    plan=json.loads((here/'technical-repeat.json').read_text())['assignments']
out='scores' if cohort=='cases' else 'scores-repeat'
while True:
    for route in dict.fromkeys(r for r,a in plan):evaluate.main(route)
    if all((here/out/f'{r}-{a}.json').is_file() for r,a in plan if a!='A'):break
    time.sleep(3)
