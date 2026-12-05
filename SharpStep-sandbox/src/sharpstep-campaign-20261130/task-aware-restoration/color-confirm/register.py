from pathlib import Path
import json
import hashlib
HERE=Path(__file__).resolve().parent
OLD=HERE.parents[2]/'sharpstep-campaign-20261128'
source=(OLD/'specialist-confirm/register.py').read_text()
start=source.index('profiles =')
stop=source.index('assert not {c[')
core=source[start:stop].replace('range(1800)','range(45)').replace('94470001','97531001').replace('seed+1000000','seed+900000').replace('specialist-native','color-native').replace('i+1:04','i+1:03')
env={'np':__import__('numpy')}
exec(core,env)
prior=json.loads((OLD/'specialist-confirm/design.json').read_text())
prior['clips']=env['clips']
assert not ({c['seed'] for c in prior['clips']}&{c['seed'] for c in json.loads((OLD/'specialist-confirm/design.json').read_text())['clips']})
(HERE/'design.json').write_text(json.dumps(prior,indent=1)+'\n')
