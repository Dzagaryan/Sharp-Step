import concurrent.futures,os,subprocess,sys,time
from pathlib import Path
r=Path(__file__).resolve().parent;src=Path(sys.argv[1]);dest=Path(sys.argv[2])
while len(list(src.glob('*.npz')))<40:time.sleep(1)
# File-count can precede the completion of ZIP writes in another process.
import zipfile
while True:
 try:
  for p in src.glob('*.npz'):
   with zipfile.ZipFile(p) as z:assert 'meta.npy' in z.namelist()
  break
 except (zipfile.BadZipFile,AssertionError):time.sleep(1)
def lane(pair):
 name,cpu=pair
 subprocess.run(['taskset','-c',str(cpu),'/home/robotics/controlr-rsi-repro/venv/bin/python','-B','fit.py',name,str(src),str(dest)],cwd=r,check=True,
  env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
cpus=[int(x) for x in os.environ.get('SHARPSTEP_FIT_CPUS','20,24,26,30').split(',')]
with concurrent.futures.ThreadPoolExecutor(len(cpus)) as ex:list(ex.map(lane,zip(('common_geom','common_color','only_R','only_S'),cpus,strict=True)))
