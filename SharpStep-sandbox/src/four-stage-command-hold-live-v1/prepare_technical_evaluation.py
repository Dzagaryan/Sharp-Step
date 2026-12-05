"""Use the same scoring entry points on the separate complete station repeat."""
import json
from pathlib import Path
H=Path(__file__).resolve().parent
root=H/'technical-evaluation';cases=root/'cases';cases.mkdir(parents=True,exist_ok=True)
d=json.loads((H/'design.json').read_text());plan=json.loads((H/'technical.json').read_text())
d['assignments']=plan['assignments'];routes={r for r,a in d['assignments']};d['clips']=[s for s in d['clips'] if s['clip_id'] in routes]
(root/'design.json').write_text(json.dumps(d,indent=2)+'\n')
for r,a in d['assignments']:
    path=cases/f'{r}-{a}'
    if not path.exists():path.symlink_to('../../technical-repeat/'+path.name,target_is_directory=True)
