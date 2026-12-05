import json,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;d=json.loads((H/'design.json').read_text())
while not all((H/'cases'/f'{r}-{a}'/'finished.txt').exists() for r,a in d['assignments']):time.sleep(2)
for name in ('score','evaluate_run','shadow'):
    with (H/(name+'.log')).open('w') as f:subprocess.run([sys.executable,'-Bu',name+'.py'],cwd=H,stdout=f,stderr=subprocess.STDOUT,check=True)
