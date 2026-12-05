"""Re-run all nine arms of first block and every pair with a previously defined station-gate failure."""
import json
import os
import subprocess,sys,time
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
d=json.loads((here/'design.json').read_text())
def invalid(out):
    e=json.loads((out/'events.json').read_text())
    with np.load(out/'wall-clock.npz') as z:ph=z['time_s'];h=z['host_s'];origin=float(z['epoch'])
    rtf=(ph[-1]-ph[0])/(h[-1]-h[0]);debt=(h-origin-ph)*1000
    centers=np.interp((np.arange(72)+.5)/30,ph,h)
    receipt=sum(x['selected'] in d['primary_frame_ids'] for x in e['acts'] if x['selected'] is not None)
    return bool(np.quantile(debt,.95,method='inverted_cdf')>10 or debt[-1]>20 or rtf<.98 or 71/(centers[-1]-centers[0])<29.4 or np.quantile(1000*np.diff(centers),.95,method='inverted_cdf')>45 or receipt<57)
if __name__=='__main__':
    rows=d['assignments']
    while not all((here/'cases'/f'{r}-{a}'/'finished.txt').is_file() for r,a in rows):time.sleep(2)
    bad={tuple(ra) for ra in rows if invalid(here/'cases'/('-'.join(ra)))}
    chose={tuple(ra) for ra in rows if ra[0]==d['clips'][0]['clip_id']}
    chose.update(bad)
    for r,a in bad:
        chose.add((r,'A'))
        if a=='A':chose.update(tuple(ra) for ra in rows if ra[0]==r)
    ordered=[ra for ra in rows if tuple(ra) in chose]
    (here/'technical-repeat.json').write_text(json.dumps(dict(failed_initial=sorted(bad),assignments=ordered),indent=2)+'\n')
    for r,a in ordered:
        subprocess.run([sys.executable,str(here/'launch.py'),r,a],env=dict(os.environ,SHARPSTEP_LIVE_COHORT='technical-repeat'),check=True)
