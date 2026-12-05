"""Penalise every absent or partly hidden original surface identically in each profile."""
import json
import sys
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text())

frames, patches = map(read, sys.argv[1:3])
output = {}
for rate_delay in ('200_0', '10_20'):
    methods = {}
    for method in ('H', 'C', 'GI', 'GCI'):
        family_stats = []
        for family, geometry in patches.items():
            if not geometry['primary']:
                continue
            observations = frames[family + '_H']
            phases = [key for key in observations
                      if key.startswith(rate_delay + '_') and key.endswith('__' + method)]
            assert len(phases) == (1 if rate_delay == '200_0' else 2)
            family_phases = []
            for phase in phases:
                good = timely = loss = 0
                values = observations[phase]
                assert len(values) == 60
                for idx, row in enumerate(values):
                    err = None if idx in geometry['failed'] else row['err']
                    good += err is not None and err <= 1.5
                    timely += err is not None and err <= 1.5 and row['ms'] <= 1000/30
                    loss += 8 if err is None else min(8, err)
                family_phases.append(dict(good=good, timely=timely, penalty=loss/60))
            family_stats.append({field: sum(p[field] for p in family_phases)/len(phases)
                                 for field in family_phases[0]})
        assert len(family_stats) == 6
        methods[method] = {
            key: sum(family[key] for family in family_stats)/(6 if key == 'penalty' else 1)
            for key in ('good','timely','penalty')
        }
    output[rate_delay] = methods
Path(sys.argv[3]).write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
