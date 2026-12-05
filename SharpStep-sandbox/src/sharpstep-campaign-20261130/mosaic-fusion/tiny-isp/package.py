"""Reproducible source-and-weights archive for the selected compact per-frame ISP."""
from pathlib import Path
import gzip,tarfile,io,hashlib
D=Path(__file__).resolve().parent
def build():
    files={f:(D/f).read_bytes() for f in ('tiny.py','isp.cpp','layout.py','OPERATOR.md','selection.json')}
    for f in (D/'weights').glob('*.npy'):files['weights/'+f.name]=f.read_bytes()
    checks=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(files.items()))
    files['SHA256SUMS']=checks.encode()
    arc=D/'tiny-rggb12-source.tar.gz'
    with arc.open('wb') as o,gzip.GzipFile(filename='',fileobj=o,mode='wb',mtime=0) as g,tarfile.open(fileobj=g,mode='w') as t:
        for name,val in sorted(files.items()):
            i=tarfile.TarInfo('tiny_isp/'+name);i.size=len(val);i.mode=0o644;i.mtime=0;t.addfile(i,io.BytesIO(val))
    (D/'package.sha256').write_text(hashlib.sha256(arc.read_bytes()).hexdigest()+'  '+arc.name+'\n')
if __name__=='__main__':build()
