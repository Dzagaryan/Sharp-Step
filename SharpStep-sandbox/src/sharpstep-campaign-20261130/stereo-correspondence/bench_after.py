from pathlib import Path
import time
here=Path(__file__).resolve().parent
while not all((here/k).exists() for k in ('fresh-results.json','fresh-spatial.json')):time.sleep(3)
