import time,subprocess,sys,json
from pathlib import Path
h=Path(__file__).resolve().parent
d=json.loads((h/'design.json').read_text())
while not all((h/'cases'/f'{r}-{a}'/'finished.txt').exists() for r,a in d['assignments']):time.sleep(2)
for module in ('native_audit','native_shadow'):
    with (h/(module+'.log')).open('w') as f:
        subprocess.run([sys.executable,'-Bu',module+'.py'],cwd=h,stdout=f,stderr=subprocess.STDOUT,check=True)
