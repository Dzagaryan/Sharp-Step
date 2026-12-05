from pathlib import Path
import json,random
root=Path(__file__).resolve().parent
orig=json.loads((root.parent/'north-star-visual-stop-dev-v1/design.json').read_text());orig['duration_s']=3.48
arms=['C','S','B','A'];order=[(s['clip_id'],a) for s in orig['clips'] for a in arms]
random.Random(173406).shuffle(order)
orig['native_source']='north-star-visual-stop-dev-v1';orig['live_order']=order;orig['arms']=arms;orig['frames']=102
orig['capture']='fixed8';orig['grace_ms']=3.;orig['restoration']='Photon per-arm frozen geometry head';orig['roi']='entire delivered RGB, largest connected red/green component, original sealed detector'
(root/'design.json').write_text(json.dumps(orig,indent=2)+'\n')
