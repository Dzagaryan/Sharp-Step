import hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
def manifest(out,files):
    lines=[]
    for p in sorted(set(files)):
        with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
        lines.append(f'{h}  {p}\n')
    (H/out).write_text(''.join(lines))
deps=[Path('../north-star-causal-affine-tracker-dev-v1/tracker.py'),Path('../north-star-native-full-proprioception-dev-v1/audit_case.py'),Path('../north-star-wide-adc-servo-integration-dev-v1/camera.py'),Path('../north-star-wide-adc-servo-integration-dev-v1/native.py'),Path('../north-star-wide-adc-servo-integration-dev-v1/moving.so'),Path('../north-star-moving-target-deadline-dev-v1/world.py')]
manifest('dependencies.sha256',deps)
manifest('physical.sha256',[p for p in Path('cases').rglob('*') if p.is_file() and p.name!='runtime.log'])
files=['registration.sha256','correction.sha256','registered-utc.txt','implementation.sha256','dependencies.sha256','physical.sha256','README.md','results.json','ray.py','score.py','audits.py','summarize.py','report.py','seal.py','reproduce.sh','assignments-station-acquired.txt','assignments-station-released.txt']
manifest('completed.sha256',[Path(f) for f in files]+list(Path('scores').glob('*.json'))+list(Path('checked').glob('*.json')))
