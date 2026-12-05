from pathlib import Path
import time,datetime,subprocess,sys
ROOT=Path(__file__).resolve().parent;first=ROOT.parent/'north-star-agc-native-dev-v1'
while True:
    n=sum(1 for _ in (first/'cases').glob('*/finished.txt'));assert n<=24
    if n==24:break
    time.sleep(3)
(ROOT/'prerequisite-cleared.txt').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat()+' 24/24 AGC finished\n')
subprocess.run([sys.executable,'launch.py','live'],check=True,cwd=ROOT)
