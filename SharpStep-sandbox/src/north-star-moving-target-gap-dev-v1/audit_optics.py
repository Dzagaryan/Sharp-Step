"""Независимое повторное получение кадров во время пропуска и после возобновления."""
import sys,importlib.util
from pathlib import Path
root=Path(__file__).resolve().parent
parent=root.parent/'north-star-moving-target-deadline-dev-v1'
sys.path.insert(0,str(parent))
s=importlib.util.spec_from_file_location('trajectory_to_raw',parent/'audit_render.py')
opt=importlib.util.module_from_spec(s);s.loader.exec_module(opt)
# code of parent audit fixes [0, probe, 71]; ask duplicate checks only if the same exposure is rebound.
def run():
    d=opt.read(root/'design.json')
    by_name={r['clip_id']:r for r in d['clips']}
    out={}
    for name,jobs in d['experimental_stages'].items():
        if name=='confirm' and not opt.read(root/'confirmation-decision.json')['confirmed']:continue
        for route,a in jobs:
            r=by_name[route];n=int(a[3:]) if a.startswith('gap') else int(a=='omit')
            opt.ROOT=root
            # First correct delivery depends on the branch; receipt and geometry already audited by score.py.
            _,cold=opt.audit(d,dict(r,probe=r['probe']),a,name)
            _,warm=opt.audit(d,dict(r,probe=r['probe']+n),a,name) if n else (None,[])
            out[(route+'-'+a)]=sorted(set(cold+warm))
    opt.as_json(root/'radiance-audit.json',dict(new_native_branches=len(out),distinct_frame_branch_pairs=sum(map(len,out.values())),frames=out))
if __name__=='__main__':run()
