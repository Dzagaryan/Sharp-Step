"""Only count completed sibling work. Acquire station lock before any new physical camera process."""
from pathlib import Path
import time,sys,subprocess,datetime
ROOT=Path(__file__).resolve().parent;other=ROOT.parent/'north-star-variable-light-photon-confirm-v1'
while True:
    n=sum(1 for p in (other/'cases').glob('*/finished.txt'))
    assert n<=72
    if n==72 and (other/'station-released-utc.txt').is_file():break
    time.sleep(4)
(ROOT/'prerequisite-cleared.txt').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat()+' 72/72 finished markers\n')
subprocess.run([sys.executable,'launch.py','live'],cwd=ROOT,check=True)
