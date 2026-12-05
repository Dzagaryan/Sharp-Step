"""Rebuild in an isolated directory; test the shipped paths against the frozen scientific arrays."""
from shared import *
import tempfile,subprocess,tarfile,sys,hashlib
from runtime import CameraISP
code=load('dual_python_runtime',D/'dual.py')
def main():
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp)/'adaptive_isp'
        with tarfile.open(D/'adaptive-rggb12-source.tar.gz') as t:
            for v in t:
                n=Path(v.name);assert v.isfile() and n.parts[0]=='adaptive_isp' and '..' not in n.parts
                path=Path(tmp)/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(t.extractfile(v).read())
        subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=dst,check=True,stdout=subprocess.DEVNULL)
        subprocess.run(['g++','-std=c++17','-O3','-mavx2','-fPIC','-shared','-ffp-contract=off','inner.cpp','-o','dual.so'],cwd=dst,check=True)
        driver=load('portable_driver',dst/'runtime.py');ops={m:driver.CameraISP(m,dst) for m in ['mhc','wiener','old','refit','global','inner','adaptive']}
        rt=code.Dual();count=0;worst={k:0 for k in ops};area=0
        for key in ('0031','0038','0045'):
            for group in GROUPS:
                for f in (0,5):
                    with np.load(D/'data/val'/key/f'{group}-{f}.npz') as ar:
                        buf=pack(ar['raw']);imgs,_=code.make_outputs(rt,buf,ar['sharp'])
                    for m,op in ops.items():
                        expected={'global':'refit-fix-10','inner':'inner-3','adaptive':'switch'}.get(m,m)
                        rgb=op.process(buf)
                        diff=np.abs(rgb.astype('i2')-imgs[expected]);worst[m]=max(worst[m],int(diff.max()));area+=np.sum(diff!=0);count+=rgb.size
        for op in ops.values():
            try:op.process(buf[:-1])
            except ValueError:pass
            else:raise AssertionError('short frame must fail')
            op.close()
        rt.close()
    assert max(worst.values())<=1
    write(D/'portable-check.json',dict(values=count,maximum_lsb=worst,changed_values=int(area),short_frame_rejections=7,archive_sha256=hashlib.sha256((D/'adaptive-rggb12-source.tar.gz').read_bytes()).hexdigest()))
if __name__=='__main__':main()
