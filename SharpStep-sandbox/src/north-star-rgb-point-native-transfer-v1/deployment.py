"""Фиксация фактического решения разработчика до первого нового RGB."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;source=H.parent/'north-star-rgb-point-assignment-dev-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def snapshot():
    files=[source/n for n in ('deploy.json','selector.py','selection.json','REGISTRATION.md','operator.sha256','registration.sha256')]
    return dict(approved=bool(json.loads(files[0].read_text())['approved']),files={str(p.relative_to(H.parent)):sha(p) for p in files},gate_result=json.loads(files[0].read_text()))
if __name__=='__main__':
    p=H/'admission.json';data=snapshot()
    if p.exists():assert data==json.loads(p.read_text())
    else:p.write_text(json.dumps(data,indent=2)+'\n')
