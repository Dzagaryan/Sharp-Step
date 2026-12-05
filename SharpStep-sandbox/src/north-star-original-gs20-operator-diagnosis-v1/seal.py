from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent;D=json.loads((R/'design.json').read_text())
def make(name,files):
 with open(name+'.sha256','w') as dest:
  for p in sorted(set(map(Path,files))):
   with open(p,'rb') as src:d=hashlib.file_digest(src,'sha256').hexdigest()
   print(d,'',p,file=dest)
files=[]
for c in D['jobs']:
 k=c['clip'];s=c['split']
 files.extend([f'../north-star-original-motion-range-v1/scores/corpus-{k}.json',f'../go2-gs-headroom-v1/{s}/{k}.json',f'../north-star-motion-dev-v1/gs-predictions/{k}.npz'])
 if c['starts']:files.extend([f'../go2-gs-corpus-v1/{p}/{k}.npz' for p in ('frames','motion')])
files.extend(['../go2-gs-corpus-v1/manifest.json','../north-star-original-motion-range-v1/results.json'])
make('inputs',files)
make('completed',[p for p in Path('.').glob('*') if p.is_file() and p.name!='completed.sha256' and not p.name.endswith('.log')]+list(Path('scores').glob('*.json'))+list(Path('timing').glob('*.json')))
