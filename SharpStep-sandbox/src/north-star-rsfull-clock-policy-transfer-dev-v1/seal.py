import hashlib
from pathlib import Path
from common_clock import ROOT,PRIOR,SOURCE,src,read

def manifest(files,out):
    rows=[]
    for p in sorted(set(files)):
        with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        rows.append(f'{digest}  {p}\n')
    (ROOT/out).write_text(''.join(rows))
d=read(ROOT/'design.json')
manifest([p for path in (ROOT/'cases').iterdir() for p in (Path('cases')/path.name).rglob('*') if p.is_file() and p.name!='runtime.log'],'physical.sha256')
deps=[Path('../north-star-rsfull-single-frame-clock-dev-v1')/x for x in ('check_case.py','check_ingress.py','score_clock.py','native.py')]+[Path('../north-star-actor-time-marker-native-dev-v1')/x for x in ('completed.sha256','design.json','centroid.py','native.py')]
for c in d['clips']:
    for policy in ('hold','linear'):
        dep=Path('../north-star-actor-time-marker-native-dev-v1/cases')/(c['clip_id']+'-'+policy)
        deps.extend(dep/x for x in ('events.json','actors.npz','wall-clock.npz','physics/trajectory.npz','vision/motor-rgb.npz','vision/frames.npz','vision/adc14.npy','physical-target.npz'))
manifest(deps,'dependencies.sha256')
manifest([Path(k) for k in ('registration.sha256','implementation.sha256','dependencies.sha256','physical.sha256','README.md','results.json','summarize.py','report.py','check_case.py','audits.py','finish.py','seal.py','reproduce.sh','registered-utc.txt','station-released-utc.txt','repeated-scores.json')]+list(Path('scores').glob('*.json')),'completed.sha256')
