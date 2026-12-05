from pathlib import Path
import json,sys,hashlib
import numpy as np,torch,cv2
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'deadline-optics'))
from replay import actor
def run():
    model=actor();torch.set_num_threads(1);out=[]
    for src in sorted((D/'actors').glob('*.npz')):
        with np.load(src) as z,torch.inference_mode():
            obs=z['obs'];a=z['actions'];net=model(torch.from_numpy(obs)).numpy()
            rows=dict(key=src.stem,n=len(obs),max_abs_published_actor=float(np.max(abs(a-net))),max_abs_prevaction=float(np.max(abs(obs[1:,36:48]-a[:-1]))),
                      max_abs_joints_rad=float(np.max(abs((net*z['scale']+z['offset'])[:,z['order']]-z['joint']))))
            assert rows['max_abs_published_actor']<2e-5 and rows['max_abs_prevaction']<1e-6 and rows['max_abs_joints_rad']<2e-5
            out.append(rows)
    assert len(out)==12
    (D/'actor-audit.json').write_text(json.dumps(dict(total=sum(v['n'] for v in out),rows=out,sha256=hashlib.sha256((D.parents[3]/'assets/go2-rough/policy.pt').read_bytes()).hexdigest()),indent=1)+'\n')
if __name__=='__main__':run()
