"""Full second block repeat after spotting strong raw-to-RGB jitter in zero-wait B."""
import json,os,sys,subprocess,time
from pathlib import Path
H=Path(__file__).resolve().parent
env=dict(os.environ,SHARPSTEP_LIVE_COHORT='cadence-diagnostic')
rows=json.loads((H/'technical-repeat.json').read_text())['assignments']
while not all((H/'technical-repeat'/('-'.join(ra))/'finished.txt').is_file() for ra in rows):time.sleep(2)
d=json.loads((H/'design.json').read_text())
for route,arm in d['assignments']:
    if route==d['clips'][1]['clip_id']:
        subprocess.run([sys.executable,str(H/'launch.py'),route,arm],env=env,check=True)
subprocess.run([sys.executable,str(H/'evaluate.py'),d['clips'][1]['clip_id']],env=env,check=True)
