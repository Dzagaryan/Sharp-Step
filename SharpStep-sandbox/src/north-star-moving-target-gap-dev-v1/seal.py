import hashlib
from pathlib import Path
def manifest(name,files):
    with open(name+'.sha256','w') as out:
        for path in sorted(set(map(Path,files))):
            with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
            print(digest,'',path,file=out)
src=Path('../north-star-moving-target-deadline-dev-v1')
paths=list(Path('core').rglob('*'))+list(Path('confirm').rglob('*'))
paths.extend(src.glob('cases/*-base/*'));paths.extend(src.glob('cases/*-omit/*'));paths.extend(src.glob('cases/*-base/physics/trajectory.npz'));paths.extend(src.glob('cases/*-omit/physics/trajectory.npz'));paths+=list((src/'calibration/moving-calibration-base').rglob('*'))
manifest('inputs',(p for p in paths if p.is_file()))
manifest('completed',[p for p in Path('.').iterdir() if p.is_file() and p.name not in ('completed.sha256','collect.log')])
