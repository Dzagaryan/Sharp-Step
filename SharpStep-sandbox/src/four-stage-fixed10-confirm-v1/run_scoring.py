import json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent
D=json.loads((H/'design.json').read_text())
while not all((H/'cases'/f'{r}-{a}'/'finished.txt').is_file() for r,a in D['assignments']):time.sleep(2)
with (H/'score.log').open('w') as f:subprocess.run([sys.executable,'-Bu','score.py'],cwd=H,stdout=f,stderr=subprocess.STDOUT,check=True)
subprocess.run([sys.executable,'-Bu','confirm.py'],cwd=H,check=True)
with (H/'shadow.log').open('w') as f:subprocess.run([sys.executable,'-Bu','shadow.py'],cwd=H,stdout=f,stderr=subprocess.STDOUT,check=True)
