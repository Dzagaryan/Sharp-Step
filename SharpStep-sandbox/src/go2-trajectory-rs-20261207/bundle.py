"""Package numeric evidence with the PDF; immutable content hashes identify raw files."""
import csv, ctypes, hashlib, io, json, os, sys, shutil, zipfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
D=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest(path,paths):
    with path.open('w') as f:
        w=csv.writer(f);w.writerow(('relative_path','bytes','mtime_utc','sha256'))
        for p in sorted(set(paths)):
            st=p.stat();w.writerow([os.path.relpath(p,D),st.st_size,datetime.fromtimestamp(st.st_mtime,timezone.utc).isoformat(),sha(p)])
def main():
    files=list(D.glob('*.py'))+list(D.glob('*.sh'))+list(D.glob('*.cpp'))+list(D.glob('*.so'))+list(D.glob('*.txt'))+list(D.glob('*.json'))
    for sub in ('native','routes','images','weights_causal','scores','rates','rectification','logs'):
        files.extend(p for p in (D/sub).rglob('*') if p.is_file() and p.name!='bundle-release.log')
    files+=list((D/'arrays_causal').rglob('*.npy'))+list((D/'arrays_causal').rglob('ids.csv'))+list((D/'tables').glob('*.csv'))+[D/'tables/example.png']
    manifest(D/'run-files.csv',files)
    ar=D.parent/'sharpstep-campaign-20261128/fast-imu';project=D.parents[1]
    deps=[ar/'motion.py',ar/'weights.npz',ar/'PROTOCOL.md',project/'control_gs/scene.cpp',project/'control_gs/render.py']+[p for p in (project/'assets/go2-rough').rglob('*') if p.is_file()]
    manifest(D/'dependency-files.csv',deps)
    dest=D/'tables/study-data.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in files+[D/'run-files.csv',D/'dependency-files.csv']:
            rel=p.relative_to(D).as_posix()
            take=(len(p.relative_to(D).parts)==1 and p.suffix not in ('.so',)) or (rel.startswith(('scores/','tables/','rectification/')) and p.suffix=='.csv') or rel.startswith('weights_causal/') or rel in ('scores/test/roster.npz','rates/grid.json','rectification/selection.json','tables/example.png') or ('/ids' in rel and p.suffix in ('.csv','.npz')) or (rel.startswith('logs/') and p.suffix=='.log')
            if take:z.write(p,rel)
        for p in deps[:5]:z.write(p,'shared-source/'+p.parent.name+'/'+p.name)
        for p in sorted((D/'scores/test').glob('*.npz')):
            if p.stem=='roster':continue
            with np.load(p) as x:
                mem=io.BytesIO();np.savez(mem,mse=x['mse']);z.writestr('frame-values/traj-'+p.name,mem.getvalue())
        for p in sorted((D/'rates').glob('[0-9][0-9][0-9].npz')):
            with np.load(p) as x:
                mem=io.BytesIO();np.savez(mem,mse=x['mse'],counts=x['counts']);z.writestr('frame-values/frequency-'+p.name,mem.getvalue())
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None
    final=D.parents[3]/'exports/SharpStep-Go2-команды-траектория-rolling-shutter-2026-12-07.pdf'
    out=final.with_suffix('.partial.pdf');argv=['qpdf',str(D/'tables/report-body.pdf'),'--add-attachment',str(dest),'--',str(out)]
    lib=ctypes.CDLL('libqpdf.so.29');a=(ctypes.c_char_p*(len(argv)+1))(*[s.encode() for s in argv],None);lib.qpdfjob_run_from_argv.argtypes=[ctypes.POINTER(ctypes.c_char_p)]
    if lib.qpdfjob_run_from_argv(a)!=0:raise RuntimeError('qpdf')
    out.replace(final);print(final,final.stat().st_size,sha(final))
if __name__=='__main__':main()
