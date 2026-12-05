"""Подписывает реально использованные архивы и нулевое раскрытие перспективного набора."""
import hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
def manifest(name,files):
    text=[]
    for p in sorted(set(files)):
        with p.open('rb') as f:dig=hashlib.file_digest(f,'sha256').hexdigest()
        text.append(f'{dig}  {p}\n')
    Path(name).write_text(''.join(text))
base=Path('../north-star-ready-point-prospective-v1')
refs=[base/'design.json']
for n in range(1,7):
    for a in ('ready-lk','ready-affine'):
        c=base/'cases'/f'prospective-{n:02}-{a}'
        for tail in ('vision/frames.npz','vision/motor-rgb.npz','events.json','actors.npz','wall-clock.npz','physical-target.npz','physics/trajectory.npz'):
            refs.append(c/tail)
        refs.append(base/'scores'/(c.name+'.json'))
src=Path('../north-star-affine-native-point-dev-v1')
refs.extend(src/k for k in ('geometry.py','ray.py','surface.py','point.py'))
refs.append(Path('../north-star-causal-affine-tracker-dev-v1/tracker.py'))
refs.extend(Path('../north-star-rgb-point-assignment-dev-v1')/k for k in ('deploy.json','selector.py','selection.json','phase-A.json','phase-B.json'))
manifest('archive.sha256',refs)
assert not Path('cases').exists()
items=['REGISTRATION.md','FALLBACK_ANALYSIS.md','FIXED_RAYS.md','FIXED_RAY_RESULTS.md','README.md','registered-utc.txt','fixed-rays-registered.txt','registration.sha256','archive.sha256','fallback-registration.sha256','fixed-rays-design.sha256','admission.json','design.json','register.py','selector_link.py','geometry_ref.py','native.py','launch.py','score.py','audits.py','fallback.py','fallback_report.py','fixed_rays.py','run_fixed.py','fixed_report.py','deployment.py','seal.py','reproduce.sh','fallback-results.json','fallback-repeat.json','fallback-summary.json','fixed-rays.json','fixed-rays-repeat.json','fixed-ray-summary.json']
manifest('completed.sha256',[Path(k) for k in items])
