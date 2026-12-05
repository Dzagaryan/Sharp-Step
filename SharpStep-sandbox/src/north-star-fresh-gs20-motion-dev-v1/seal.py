from pathlib import Path
import hashlib,json
def out(name,paths):
 with open(name+'.sha256','w') as dst:
  for p in sorted(set(map(Path,paths))):
   with p.open('rb') as f:s=hashlib.file_digest(f,'sha256').hexdigest()
   dst.write(f'{s}  {p}\n')
items=[p for k in ('physical','images') for p in Path(k).rglob('*') if p.is_file()]
for h in json.loads(Path('train-only.json').read_text())['clips']:items.append(Path('..')/h['file'])
items.extend(map(Path,('../go2-gs-corpus-v1/design.json','../../assets/go2-rough/SHA256SUMS','../../assets/go2-rough/policy.pt','../../restoration/evaluate_feature_tracks.py','../../restoration/paired_benchmark.py','../../exposure_scene.py')))
out('inputs',items)
out('completed',[p for p in Path('.').iterdir() if p.is_file() and p.name!='completed.sha256']+list(Path('scores').glob('*.json')))
