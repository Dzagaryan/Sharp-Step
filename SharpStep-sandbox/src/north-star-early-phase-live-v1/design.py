"""Register a common early phase for paired sensor/command optical systems."""
from pathlib import Path
import json
import random

root = Path(__file__).resolve().parent
prior = json.loads((root.parent/'north-star-phase-live-v1/design.json').read_text())
ids = {'edge-confirm-02', 'edge-confirm-04'}
arms = ['S0', 'P0', 'Sm6', 'Pm6']
clips = [c for c in prior['clips'] if c['clip_id'] in ids]
assignments = [a for a in prior['assignments'] if a[0] in ids]
order = [[*a, arm, material] for a in assignments for arm in arms for material in ('stop', 'go')]
random.Random(240691).shuffle(order)
assert len(order) == 16 and len(clips) == len(assignments) == 2
design = dict(prior, clips=clips, assignments=assignments, arms=arms, order=order,
              camera_phase_s={'S0':0., 'P0':0., 'Sm6':-.006, 'Pm6':-.006})
(root/'design.json').write_text(json.dumps(design, indent=2)+'\n')
