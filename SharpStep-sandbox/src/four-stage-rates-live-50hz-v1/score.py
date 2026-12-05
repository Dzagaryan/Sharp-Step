"""Use same shared landmarks, public motor receipts, assigned IDs and timing thresholds."""
import json,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'four-stage-rates-live-v1'))
import evaluate
evaluate.H=H
evaluate.D=json.loads((H/'design.json').read_text())
evaluate.ASSIGNED=evaluate.np.array(evaluate.D['primary_frame_ids'])
evaluate.WINDOWS=evaluate.ASSIGNED[::12]
while True:
    for route in evaluate.D['clips']:evaluate.main(route['clip_id'])
    if all((H/'scores'/f'{r}-{a}.json').exists() for r,a in evaluate.D['assignments'] if a!='A'):break
    time.sleep(3)
