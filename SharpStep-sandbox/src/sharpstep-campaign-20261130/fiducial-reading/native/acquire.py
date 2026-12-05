import os,sys,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent))
from paths import module,RUN
native=module('frozen_native_fiducial_acquisition',RUN/'sharpstep-campaign-20261128/compact-confirm/acquire.py')
native.HERE=root;native.DESIGN=root/'design.json';native.CORES=('18,19','22,23')
if __name__=='__main__':
 assert (root.parent/'freeze.sha256').is_file()
 subprocess.run(['sha256sum','--quiet','-c','freeze.sha256'],cwd=root.parent,check=True)
 clips=native.motions.read(native.DESIGN)['clips']
 if len(sys.argv)>1:native.record(next(s for s in clips if s['clip_id']==sys.argv[2]),int(sys.argv[3])+509310)
 else:
  with ThreadPoolExecutor(2) as ex:failed=sum(ex.map(native.run_lane,[(clips,i) for i in range(2)]),[])
  if failed:raise RuntimeError(failed)
