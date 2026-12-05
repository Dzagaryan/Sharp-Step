"""Write reproducibility manifests for the external dependencies, recorded bytes and final deliverables."""
from pathlib import Path
import os
from paths import H,B,NEW,RUN,P,digest,read
def index(name,paths):
 pp=sorted(set(Path(p).resolve() for p in paths))
 for p in pp:
  if not p.is_file():raise FileNotFoundError(p)
 (H/name).write_text(''.join(f'{digest(p)}  {os.path.relpath(p,H)}\n' for p in pp))
def main():
 deps=[
  P/'control_gs/motions.py',P/'control_gs/render.py',RUN/'north-star-fast-turn-preview-optics-dev-v1/weighted_kernel.cpp',
  RUN/'north-star-fast-turn-preview-optics-dev-v1/imaging.py',RUN/'sharpstep-campaign-20261128/compact-confirm/acquire.py',
  RUN/'north-star-wall-clock-v1/tile_noise.py',RUN/'north-star-wall-clock-v1/gather_launcher.py',RUN/'north-star-readout-bench-v1/optimized.py',B/'fast-restoration/portable/history.py',B/'fast-restoration/portable/runtime.py',B/'fast-restoration/portable/libphoton.so',
  B/'fast-restoration/portable/photon.cpp',B/'fast-restoration/portable/video.pt',B/'temporal-network/stream.py',
  B/'temporal-network/weights/841135/video.pt',B/'variance-bm3d/operator_bm3d.py',B/'causal-frame-fusion/independent/design.json',
  B/'restoration-confirm/design.json',B/'fast-confirm/design.json']
 for d,ids in [(B/'causal-frame-fusion/independent',['0001','0006','0012','0018','0024','0030']),(B/'restoration-confirm',[f'{k:04d}' for k in range(1,91)]),(B/'fast-confirm',[f'{k:04d}' for k in range(1,61)])]:
  for key in ids:
   deps+=[d/'motion'/(key+'.npz'),d/'outcomes'/(key+'.json')]
   a=d/'geometry'/(key+'.json')
   if a.is_file():deps.append(a)
 for key in range(1,61):deps.append(B/'fast-confirm/images'/f'{key:04d}'/'38.npz')
 index('dependency.sha256',deps)
 dirs=['captures','events','native/motion','native/outcomes','background','deadline-receipts','head-offline','head-live-receipts','matched-receipts','third-receipts','loss-map-worlds','foils-truth','foils-events','geometry-receipts','zone-evaluator','zone-host']
 payload=[p for d in dirs for p in (H/d).rglob('*') if p.is_file()]
 for name in ['inventory-results','inventory-strict','inventory-two']:payload.append(H/read(H/(name+'.json'))['ledger'])
 index('payload.sha256',payload)
 names=[p for p in H.iterdir() if p.is_file() and p.suffix in ['.py','.md','.json','.pdf','.png','.cpp','.so','.txt','.sha256'] and p.name!='deliverables.sha256']
 index('deliverables.sha256',names+[NEW/'acquire.py',NEW/'design.json'])
if __name__=='__main__':main()
