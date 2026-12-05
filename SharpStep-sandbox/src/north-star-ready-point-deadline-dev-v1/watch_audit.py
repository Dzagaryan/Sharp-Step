from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,time,sys,subprocess,json
D=Path(__file__).resolve().parent;design=json.loads((D/'design.json').read_text())
def lane(routes,cpu):
    for r in routes:
        arms=[a for s,a in design['assignments'] if s==r]
        while not all((D/'cases'/(r+'-'+a)/'finished.txt').is_file() for a in arms):time.sleep(2)
        for phase in ('scores','repeat'):
            subprocess.run([sys.executable,'-B','audit.py',phase,'--only',r,'--cpus',str(cpu)],cwd=D,check=True)
order=sorted(design['probes'],key=lambda r:max(i for i,(s,a) in enumerate(design['assignments']) if s==r))
with ThreadPoolExecutor(2) as ex:list(ex.map(lane,[order[::2],order[1::2]],[23,25]))
