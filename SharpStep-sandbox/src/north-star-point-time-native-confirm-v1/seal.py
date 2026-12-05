"""Проверяемые входы и результаты пакета; независимые соседние материалы подписываются владельцем."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent
def manifest(name,paths):
    rows=[]
    for p in sorted(set(paths)):
        with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
        rows.append(f'{h}  {p.relative_to(H)}\n')
    (H/name).write_text(''.join(rows))
manifest('physical.sha256',[p for p in (H/'cases').rglob('*') if p.is_file() and p.name!='runtime.log'])
manifest('completed.sha256',[H/p for p in ('README.md','results.json','registered-utc.txt','registration.sha256','implementation.sha256','dependencies.sha256','physical.sha256','assignments-station-acquired.txt','assignments-station-released.txt','control_prediction.py','IMPORT_CORRECTION.md','import-failure/launch.log','import-failure/time-confirm-02-ready-GI/runtime.log','score.py','summarize.py','audits.py','report.py','reproduce.sh','seal.py')]+list((H/'scores').glob('*.json'))+list((H/'checked').glob('*.json')))
