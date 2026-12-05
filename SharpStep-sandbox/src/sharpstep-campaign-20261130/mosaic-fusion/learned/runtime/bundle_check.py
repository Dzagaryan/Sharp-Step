from pathlib import Path
import tempfile,subprocess,sys,tarfile,os,json
HERE=Path(__file__).resolve().parent
child="""
from pathlib import Path
import sys,cv2,torch,zlib,json
import numpy as np
place,source,ref=sys.argv[1:4];sys.path.insert(0,place)
from engine import Engine
torch.set_num_threads(1);cv2.setNumThreads(1)
with np.load(source) as f:raw=f['raw_50_20'][-12:]
raw=np.stack([np.where(np.indices(a.shape[:2])[0]%2==0,np.where(np.indices(a.shape[:2])[1]%2==0,a[...,0],a[...,1]),np.where(np.indices(a.shape[:2])[1]%2==0,a[...,1],a[...,2])) for a in raw])
codes=(128+np.rint(raw.astype('f4')*(3840/255))).astype('<u2')
tests={}
with np.load(ref) as z:
 for arm in ('rgb','base_refit','detail_planes','base'):
  eng=Engine(arm,threads=1,workers=4);out=[]
  for j,q in enumerate(codes):
   seen={};eng.process(q.tobytes(),j,50,20,lambda i,k,v:seen.update({k:v}));out.append(list(seen.values())[-1])
  d=abs(np.stack(out).astype('i2')-z[arm]);assert d.max()<=1 and (d>0).mean()<.001
  tests[arm]=dict(max=int(d.max()),different=int((d!=0).sum()),n=int(d.size))
  if arm=='rgb':
   fresh=Engine(arm,threads=1,workers=4);a={};b={}
   eng.process(codes[0].tobytes(),20,50,20,lambda i,k,v:a.update({k:v}))
   fresh.process(codes[0].tobytes(),0,50,20,lambda i,k,v:b.update({k:v}))
   assert np.array_equal(a['candidate'],b['candidate']);fresh.close()
  eng.close()
print(json.dumps(tests))
"""
with tempfile.TemporaryDirectory() as td:
    dest=Path(td)
    with tarfile.open(HERE/'sharpstep-registered-rgb.tar.gz') as f:f.extractall(dest,filter='data')
    subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=dest,check=True,stdout=subprocess.DEVNULL)
    for name in ('kernels','feature'):
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-fPIC','-shared',name+'.cpp','-o',name+'.so'],cwd=dest,check=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONPATH='')
    source=HERE.parents[2]/'causal-frame-fusion/independent/images/0031/38.npz';ref=HERE/'references/0031/38-50.npz'
    output=subprocess.check_output([sys.executable,'-I','-c',child,str(dest),str(source),str(ref)],cwd=dest,env=env)
    d=json.loads(output);(HERE/'bundle-check.json').write_text(json.dumps(d,indent=1)+'\n')
