from pathlib import Path
import json
D=Path(__file__).parent
for split in ('val','test'):
 f=D/f'{split}-result.json'
 if not f.exists():continue
 s=json.loads(f.read_text());print(split)
 for h,x in s.items():
  print(h,'N W probes ref',x['n_windows'],x['n_with_labels'],x['n_probes'],x['verified'],'times',x['first_second_ms'],'ontime',x['n_ontime'])
  for k,v in x['absolute'].items():print(k,round(v['mean'],3),x['within_1_percent'][k]['mean'],x['pooled_q50_q95'][k])
  for k,v in x['all_diffs'].items():print('vs',k,round(v['mean'],3),[round(a,3) for a in v['ci95']],v['blocks_won'])
 f=D/f'audit-{split}.json'
 if f.exists():
  a=json.loads(f.read_text());print('clock',a['host_stage_ms'],a['max_diff_px480'])
  for h,z in a['regimes'].items():
   for name,v in z['by_age'].items():
    e=v['effect'];print(h,name,v['n_assigned'],v['n_with_labels'],v['n_points'],(e['mean'],e['ci95'],e['blocks']) if e else None)
   e=z['age_routing'];print('conditional',h,e['mean'],e['ci95'])
