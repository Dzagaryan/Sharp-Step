import json,sys
from pathlib import Path
p=Path(__file__).resolve().parent;campaign=sys.argv[1]
d=json.loads((p/'design.json').read_text())
r=[json.loads((p/(campaign+'-scores')/('-'.join(k)+'.json')).read_text()) for k in d['pilot']]
out={'qualified':all(x['qualified'] for x in r),'n':len(r),'values':[{k:v for k,v in x.items() if k!='frames'} for x in r]}
(p/(campaign+'-pilot.json')).write_text(json.dumps(out,indent=2)+'\n')
assert out['qualified']
