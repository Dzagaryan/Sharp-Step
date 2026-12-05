"""Rebuild the transfer archive and compare outputs in an isolated Python interpreter."""
import hashlib,json,os,subprocess,sys,tarfile,tempfile
from layout import *
from tiny import Tiny
PYTHON_CODE="""
import sys,json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'tiny_isp'))
from tiny import Tiny
buf=(root/'sensor.raw').read_bytes()
result={}
for l,ms in [(50,20),(1000,8)]:
 for mode in ('mhc','bilinear','wiener','reg5edge'):
  op=Tiny(mode,l,ms);out=op.process(buf)
  result[f'{l}/{mode}']=hashlib.sha256(out).hexdigest()
  try: op.process(buf[:-1])
  except ValueError: pass
  else:raise AssertionError('short packet')
  op.close()
print(json.dumps(result))
"""
def main():
    sensor=np.random.default_rng(625813).integers(0,256,124416,'u1').tobytes()
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        with tarfile.open(D/'tiny-rggb12-source.tar.gz') as arc:
            for info in arc:
                p=Path(info.name);assert info.isfile() and p.parts[0]=='tiny_isp' and '..' not in p.parts
                dest=root/p;dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(arc.extractfile(info).read())
        base=root/'tiny_isp';subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=base,check=True,stdout=subprocess.DEVNULL)
        subprocess.run(['g++','-std=c++17','-O3','-mavx2','-ffp-contract=off','-fPIC','-shared','isp.cpp','-o','libtiny_isp.so'],cwd=base,check=True)
        (root/'driver.py').write_text(PYTHON_CODE);(root/'sensor.raw').write_bytes(sensor)
        env=dict(os.environ);env.pop('PYTHONPATH',None)
        r=subprocess.run([sys.executable,'-I',str(root/'driver.py')],cwd=root,env=env,check=True,capture_output=True,text=True)
        checked=json.loads(r.stdout)
        for l,ms in LEVELS:
            for mode in ('mhc','bilinear','wiener','reg5edge'):
                op=Tiny(mode,l,ms);v=op.process(sensor);op.close()
                assert hashlib.sha256(v).hexdigest()==checked[f'{l}/{mode}']
    (D/'package-check.json').write_text(json.dumps(dict(output_values_checked=8*216*384*3,matching_outputs=list(checked),short_packet_rejections=8),indent=1)+'\n')
if __name__=='__main__':main()
