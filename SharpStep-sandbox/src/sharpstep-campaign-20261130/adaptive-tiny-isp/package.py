from shared import *
import io,hashlib,gzip,tarfile,subprocess
def build():
    out=D/'portable';out.mkdir(exist_ok=True)
    for n in ('runtime.py','dual.cpp','inner.cpp','switch.json','tables.json','refit.npy','PACKAGE.md'):(out/n).write_bytes((D/n).read_bytes())
    (out/'old.npy').write_bytes((OLD/'weights/50-reg5edge.npy').read_bytes());(out/'prior.cpp').write_bytes((OLD/'isp.cpp').read_bytes())
    (out/'hybrid.cpp').write_text((D/'hybrid.cpp').read_text().replace('../mosaic-fusion/tiny-isp/isp.cpp','prior.cpp'))
    names=sorted(p.name for p in out.iterdir() if p.name not in ('dual.so','SHA256SUMS','__pycache__'))
    (out/'SHA256SUMS').write_text(''.join(hashlib.sha256((out/n).read_bytes()).hexdigest()+'  '+n+'\n' for n in names))
    dest=D/'adaptive-rggb12-source.tar.gz'
    with dest.open('wb') as f,gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as g,tarfile.open(fileobj=g,mode='w') as t:
        for n in names+['SHA256SUMS']:
            val=(out/n).read_bytes();ti=tarfile.TarInfo('adaptive_isp/'+n);ti.size=len(val);ti.mtime=0;ti.mode=0o644;t.addfile(ti,io.BytesIO(val))
    subprocess.run(['g++','-std=c++17','-O3','-mavx2','-ffp-contract=off','-fPIC','-shared','inner.cpp','-o','dual.so'],cwd=out,check=True)
    return out
if __name__=='__main__':build()
