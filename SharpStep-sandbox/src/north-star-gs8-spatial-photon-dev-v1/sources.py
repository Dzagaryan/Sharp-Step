from pathlib import Path
import hashlib,json,os
here=Path(__file__).resolve().parent;r=here.parent;old=r/'go2-gs-corpus-v1';pre=r/'north-star-variable-light-command-optics-v1';temp=r/'north-star-light-switch-temporal-post-v1'
src=[old/'render-sha256.txt',old/'manifest.json',old/'renderer/render.py',old/'renderer/scene.cpp',r.parent/'control_gs/render.py',r.parent/'control_gs/scene.cpp',pre/'score.py',pre/'sources.sha256',pre/'scores.sha256',temp/'scores.sha256',r/'north-star-observed-light-pre-v1/light_policy.py',r/'north-star-readout-bench-v1/optimized.py',r/'north-star-readout-bench-v1/filter.so']
for v in json.loads((old/'manifest.json').read_text())['clips']:
    if v['split'] in ('train','validation'):src.extend([old/v['motion'],old/v['frames']])
def hash_file(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
(here/'sources.sha256').write_text(''.join(f'{hash_file(p)}  {os.path.relpath(p,here)}\n' for p in src))
