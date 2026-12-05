from pathlib import Path
import hashlib,json
from subprocess import run
h=Path(__file__).resolve().parent
r=json.loads((h/'results.json').read_text())
families=r['families']
assert len(families)==3 and sum(len(f['routes']) for f in families.values())==9
assert sum(f['common_count'] for f in families.values())==81
assert sum(f['board_count'] for f in families.values())==78
assert all(f['common_count']==len(f['points']) for f in families.values())
for g in r['metrics'].values():
    assert len(g)==11
for f in families.values():
    for b in f['routes'].values():
        assert b['rays']['center']['total']==12*216*384
        assert all(x['total']==12*48*216*384 for x in b['rays']['shutters'].values())
        assert b['groups']['own']['P']['eligible']==b['ordinary_eligible']
        assert b['groups']['common']['photon8']['eligible']==f['common_count']
checks={m:run(['sha256sum','--quiet','-c',m+'.sha256'],cwd=h,check=True).returncode for m in ('registration','placement','rendering','inputs','images')}
run(['diff','-qr','images','repeat/images'],cwd=h,check=True)
run(['cmp','results.json','repeat/results.json'],cwd=h,check=True)
out=dict(manifests=checks,identical_render_files=len(list((h/'images').glob('*/*'))),identical_result_sha256=hashlib.sha256((h/'results.json').read_bytes()).hexdigest(),cases=9,centers=108,shutter_integrals=432,poses_in_integrals=20736)
(h/'verification.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
