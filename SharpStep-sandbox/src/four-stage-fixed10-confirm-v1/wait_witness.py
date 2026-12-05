import json,time,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent
while not (H/'shadow.json').is_file():time.sleep(2)
subprocess.run([sys.executable,'pair_witness.py'],cwd=H,check=True)
