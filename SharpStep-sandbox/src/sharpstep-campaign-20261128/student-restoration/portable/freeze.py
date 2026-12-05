import hashlib,json,shutil
from pathlib import Path
from datetime import datetime,timezone
D=Path(__file__).resolve().parent;B=D.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def freeze():
    sel=json.loads((B/'loss-study/selection.json').read_text())
    assert not sel['engineering_only']
    weights={}
    for k,src in [('candidate',B/sel['checkpoint']),('rgb',B/sel['rgb_control']),('first_blind',D/'first_blind.pt')]:
        out=D/(k+'.pt')
        if src!=out:shutil.copyfile(src,out)
        weights[k]=dict(sha256=sha(out),file=out.name,source=str(src.relative_to(B)))
    assert weights['candidate']['sha256']==sel['sha256']
    file=D/'FROZEN.json';assert not file.exists()
    names=['scorer.py','cohort.py','student_model.py','photon_filter.py','firstblind_ref.py','deepgyro_ref.py']
    obj=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),primary_selection=sel['winner'],weights=weights,
         selection_sha256=sha(B/'loss-study/selection.json'),protocol_sha256=sha(B/'loss-study/PROTOCOL.md'),
         deepgyro_sha256='292321e8e4c717098df2c31781eb8911ebf27ea3f7465b181c28560af129a7c8',
         sources_sha256={n:sha(D/n) for n in names},sensor=dict(hz=200,delay_s=0,global_exposure_ms=20),
         dimensions=[216,384,3],reference='full-resolution linear camera RGB, uint8, no per-frame gain',seed=71103)
    file.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':freeze()
