from pathlib import Path
import hashlib
from common_clock import ROOT,SOURCE,read
def write(out,paths):
    lines=[]
    for p in sorted(set(paths)):
        with p.open('rb') as f:di=hashlib.file_digest(f,'sha256').hexdigest()
        lines.append(f'{di}  {p}\n')
    (ROOT/out).write_text(''.join(lines))
deps=[Path('../north-star-rsfull-clock-policy-transfer-dev-v1')/x for x in ('check_case.py','native.py','summarize.py')]
deps += [Path('../north-star-rsfull-single-frame-clock-dev-v1')/x for x in ('check_case.py','score_clock.py','native.py','check_ingress.py')]
deps += [Path('../north-star-half-horizon-marker-dev-v1')/x for x in ('completed.sha256','native.py','design.json')]
for c in read(ROOT/'design.json')['clips']:
    p=Path('../north-star-half-horizon-marker-dev-v1/cases')/(c['clip_id']+'-half')
    deps += [p/k for k in ('events.json','actors.npz','wall-clock.npz','physical-target.npz','vision/adc14.npy','vision/frames.npz','vision/motor-rgb.npz','physics/trajectory.npz')]
write('sources.sha256',deps)
write('physical.sha256',[p for p in Path('cases').rglob('*') if p.is_file() and p.name!='runtime.log'])
write('completed.sha256',[Path(f) for f in ('sources.sha256','physical.sha256','registration.sha256','implementation.sha256','results.json','README.md','reproduce.sh','seal.py','report.py','summarize.py','finish.py','repeated-scores.json','registered-utc.txt','station-released-utc.txt')]+list(Path('scores').glob('*.json')))
