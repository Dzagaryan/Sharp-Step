from pathlib import Path
import hashlib
H=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest(n,ps):
    (H/n).write_text(''.join(sha(p)+'  '+str(p.relative_to(H))+'\n' for p in sorted(ps)))
if __name__=='__main__':
    assert len(list((H/'cases').glob('*/finished.txt')))==42
    manifest('physical.sha256',[p for p in (H/'cases').rglob('*') if p.is_file() and p.name!='runtime.log'])
    manifest('completed.sha256',[H/k for k in ('README.md','REGISTRATION.md','registered-utc.txt','design.json','registration.sha256','implementation.sha256','dependencies.sha256','evaluation.sha256','physical.sha256','assignments-station-acquired.txt','assignments-station-released.txt','register.py','native.py','launch.py','audit.py','watch_audit.py','summary.py','report.py','reproduce.sh','seal.py','results.json','repeat-results.json')]+list((H/'scores').glob('*.json'))+list((H/'repeat').glob('*.json')))
