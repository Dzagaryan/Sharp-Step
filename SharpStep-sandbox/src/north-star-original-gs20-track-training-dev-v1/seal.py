from pathlib import Path
import json,hashlib
r=Path('.');d=json.loads(Path('design.json').read_text());runs=Path('..')
def make(name,paths):
 with open(name+'.sha256','w') as f:
  for p in sorted(set(map(Path,paths))):
   with p.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
   print(h,'',p,file=f)
src=[]
for k in [x['clip'] for x in d['train']]+d['validation']:
 for what in ('motion','frames'):src.append(runs/'go2-gs-corpus-v1'/what/(k+'.npz'))
 src.extend([runs/'north-star-motion-dev-v1/gs-predictions'/(k+'.npz'),runs/'north-star-original-motion-range-v1/scores'/('corpus-'+k+'.json')])
for k in d['validation']:src.extend([runs/'north-star-original-gs20-restorers-v1/scores/fast'/(k+'.json'),runs/'north-star-gs20-temporal-detail-dev-v1/scores'/(k+'.json')])
src+=list(Path('patches').glob('*.npz'))
make('inputs',src)
make('completed',[p for p in r.iterdir() if p.is_file() and p.name!='completed.sha256']+list(Path('scores').glob('*.json'))+list(Path('timing').glob('*.json')))
