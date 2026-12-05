from pathlib import Path
import time
import json
p=Path(__file__).resolve().parent
while sum(1 for f in (p/'records/dev').glob('*/complete.json'))<15:time.sleep(4)
for f in (p/'records/dev').glob('*/complete.json'):json.loads(f.read_text())
