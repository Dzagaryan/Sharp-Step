"""Пуск независимой выборки только по заранее зарегистрированному условию."""
from pathlib import Path
import json,subprocess,sys
root=Path(__file__).resolve().parent
d=json.loads((root/'core-results.json').read_text())['routes']
active=any(c['meas']['verified_result']=='exceeds' for r in d for c in r['stages'] if 2<=c['dose']<=8)
(root/'confirmation-decision.json').write_text(json.dumps(dict(criterion='any_visible_breach_at_gap_2_4_or_8',confirmed=active),indent=2)+'\n')
if active:
    subprocess.run([sys.executable,'run.py','confirm'],cwd=root,check=True)
