"""Check readable model caches, workspaces and attached volumes for the named file or equivalent Torch archive."""
import json,os,zipfile
from pathlib import Path
roots=[p for p in ['/home/robotics','/media/robotics','/opt','/tmp','/mnt'] if Path(p).is_dir()]
hits=[];oversize=archives=files=0;seen=set()
for root in roots:
 for folder,dirs,names in os.walk(root,followlinks=False):
  dirs[:]=[d for d in dirs if d not in ['node_modules','__pycache__','proc','sys']]
  for name in names:
   files+=1;path=Path(folder)/name
   if name=='ckpt_gyroblur_synth_epoch_300.pt': hits.append(dict(path=str(path),kind='named'))
   try:
    st=path.stat()
    if not 60_000_000<=st.st_size<=68_500_000 or (st.st_dev,st.st_ino) in seen:continue
    seen.add((st.st_dev,st.st_ino));oversize+=1
    with path.open('rb') as f:
     sig=f.read(4)
     if sig.startswith(b'\x80'):
      f.seek(0);part=f.read(500000)
      if b'intro_gyro.weight' in part and b'gyro_refine_blks' in part:hits.append(dict(path=str(path),kind='pickle-names'))
     if sig!=b'PK\x03\x04':continue
     f.seek(0)
     with zipfile.ZipFile(f) as z:
      pkls=[k for k in z.infolist() if k.filename.endswith('data.pkl') and k.file_size<2_000_000]
      for item in pkls:
       archives+=1;payload=z.read(item)
       if b'intro_gyro.weight' in payload and b'gyro_refine_blks' in payload:hits.append(dict(path=str(path),kind='torch-names'))
   except (OSError,zipfile.BadZipFile):pass
Path(__file__).with_name('cache-scan.json').write_text(json.dumps(dict(roots=roots,files=files,size_band_candidates=oversize,torch_archives=archives,hits=hits),indent=2)+'\n')
