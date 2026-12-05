import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
FULL=RUNS/'north-star-native-full-proprioception-dev-v1'
SOURCE=RUNS/'north-star-actor-time-marker-native-dev-v1'
PRIOR=RUNS/'north-star-rsfull-single-frame-clock-dev-v1'
def read(p):return json.loads(p.read_text())
def src(route,policy):return SOURCE/'cases'/f'{route}-{policy}'
def probe(route,tag,d):
    return d['probes'][route][{'e':'event','p':'event','u':'uniform','s':'sentinel'}[tag]]
def schedule(route,arm,d):
    policy,variant=arm.split('-')
    # Only original native admission slots are replayed. New images/risks never come from the reference.
    sched={int(k):list(v) for k,v in d['admission'][route+'-'+policy].items()}
    f=None if variant=='clone' else probe(route+'-'+policy,variant[0],d)
    k0=next((k for k,ids in sched.items() if f in ids),None)
    if variant not in ('clone','pc') and f is not None and k0 is not None:
        sched[k0].remove(f)
        if variant[-1]!='X':sched[k0+int(variant[-1])].append(f);sched[k0+int(variant[-1])].sort()
    return sched,f,k0
