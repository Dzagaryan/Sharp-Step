from pathlib import Path
import json
root=Path(__file__).resolve().parent
for p in ('loo','confirm','wall'):
 path=root/(p+'.json')
 if not path.exists():continue
 data=json.loads(path.read_text())
 for scheme,d in data.items():
  s=d['summary'];axis=lambda k:round(s['arms']['adaptive'][k]['mean'],5) if s['arms']['adaptive'][k]['mean'] is not None else None
  pairs=s['pairs'];g=pairs[s['strongest']] if s['strongest'] is not None else None
  print(p,scheme,s['routes'],s['assigned'],s['supported'],s['eligible'],s['selection_counts'],s['prediction_skill'])
  print('adaptive',*[axis(k) for k in ('epe','retention','full','crop')], 'best', s['strongest'],g and g['epe'], 'guards',g and g['guards_mean'],s['strict_pass'])
  if 'raw8' in pairs:print('raw8 gain',pairs['raw8']['epe'],'common gain',pairs['common']['epe'])
