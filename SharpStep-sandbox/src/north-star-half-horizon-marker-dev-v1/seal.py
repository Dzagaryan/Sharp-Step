"""Итоговая подпись собственных материалов, зависимостей и принятого архива."""
import hashlib
from pathlib import Path
from datetime import datetime,timezone
H=Path(__file__).resolve().parent
def manifest(out,files):
    rows=[]
    for p in sorted(set(files)):
        with p.open('rb') as x:h=hashlib.file_digest(x,'sha256').hexdigest()
        rows.append(h+'  '+str(p)+'\n')
    (H/out).write_text(''.join(rows))
manifest('physical.sha256',[p for p in Path('cases').rglob('*') if p.is_file() and p.name!='runtime.log'])
manifest('dependencies.sha256',[Path('../north-star-actor-time-marker-native-dev-v1')/f for f in ('audit_case.py','native.py','centroid.py','summarize.py','register.py','design.json')]+[Path('../north-star-native-full-proprioception-dev-v1')/f for f in ('audit_case.py','native.py','audit_policy.py','ingress.py')])
manifest('completed.sha256',[Path(f) for f in ('registration.sha256','implementation.sha256','dependencies.sha256','physical.sha256','results.json','README.md','build_audit.py','audit_case.py','audits.py','report.py','reproduce.sh','seal.py','summarize.py','assignments-station-acquired.txt','assignments-station-released.txt','registered-utc.txt')]+list(Path('scores').glob('*.json'))+list(Path('checked').glob('*.json')))
