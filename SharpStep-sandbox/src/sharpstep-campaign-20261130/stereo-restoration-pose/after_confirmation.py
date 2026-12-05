from pathlib import Path
import time
r=Path(__file__).resolve().parent
while not (r/'test-results.json').is_file():time.sleep(5)
