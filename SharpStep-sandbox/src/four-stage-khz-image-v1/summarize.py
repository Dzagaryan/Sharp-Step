"""Equal weight across independent starts and their three assigned branches."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
files=sorted((HERE/'scores').glob('*.csv'))
assert len(files)==6
metrics=('raw_db','geo_db','full_db','full_crop','epe','retention','short_pct','wait_ms')
methods=defaultdict(dict)
support={}
for file in files:
    waits=json.loads(file.with_suffix('.json').read_text())
    groups=defaultdict(list)
    with file.open() as f:
        for row in csv.DictReader(f): groups[row['method']].append(row)
    assert len(groups)==114 and all(len(rows)==7 for rows in groups.values())
    for method,rows in groups.items():
        n=sum(int(x['eligible']) for x in rows)
        item={k:mean(float(x[k]) for x in rows) for k in metrics[:4]}
        item.update(epe=sum(int(x['eligible'])*float(x['epe']) for x in rows if x['epe'])/n if n else None,
                    retention=100*sum(int(x['kept']) for x in rows if x['kept'])/n if n else None,
                    short_pct=100*sum(int(x['short']) for x in rows)/84,wait_ms=waits[method])
        methods[method][file.stem]=item
        support[file.stem]=dict(points=n,windows=sum(int(x['eligible'])>0 for x in rows))

def average(values):
    return {k:mean(x[k] for x in values if x[k] is not None) if any(x[k] is not None for x in values) else None for k in metrics}

reports={}
for method,cases in methods.items():
    families={k:average([v for c,v in cases.items() if c.startswith(k)]) for k in ['khz-01','khz-02']}
    reports[method]=dict(mean=average(list(families.values())),families=families,cases=cases)
metadata=dict(support=support,exposures=['adaptive','fixed20'],methods=reports)
(HERE/'results.json').write_text(json.dumps(metadata,indent=1,allow_nan=False)+'\n')
with (HERE/'comparisons.csv').open('w') as f:
    writer=None
    for name,record in reports.items():
        camera,other=name.split('/')
        if other=='A':continue
        a=reports[camera+'/A']['mean'];b=record['mean']
        row=dict(camera=camera,other=other,full_db_A_minus_other=a['full_db']-b['full_db'],
                 crop_db_A_minus_other=a['full_crop']-b['full_crop'],epe_A_minus_other=a['epe']-b['epe'] if a['epe'] is not None else None,
                 retention_pp_A_minus_other=a['retention']-b['retention'] if a['retention'] is not None else None,
                 barrier_ms_other_minus_A=b['wait_ms']-a['wait_ms'])
        if writer is None:writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
        writer.writerow(row)
print(json.dumps(support),flush=True)
