from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys
HERE=Path(__file__).resolve().parent
FID=HERE.parents[2];sys.path.insert(0,str(FID))
from paths import module,RUN
native=module('frozen_native_resolution_confirmation',RUN/'sharpstep-campaign-20261128/compact-confirm/acquire.py')
native.HERE=HERE;native.DESIGN=HERE/'design.json';native.CORES=('18,19','22,23')
if __name__=='__main__':
    clips=native.motions.read(native.DESIGN)['clips']
    if len(sys.argv)>1:
        native.record(next(s for s in clips if s['clip_id']==sys.argv[2]),int(sys.argv[3])+691741)
    else:
        subprocess.run(['sha256sum','--quiet','-c','acquisition.sha256'],cwd=HERE,check=True)
        with ThreadPoolExecutor(2) as ex:failed=sum(ex.map(native.run_lane,[(clips,i) for i in range(2)]),[])
        if failed:raise RuntimeError(failed)
