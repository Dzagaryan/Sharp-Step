import os
import numpy as np,cv2
from paths import H,write
from pre_head import PreHead
from geometry_reader import GeometricRead
from inventory_frontend import InventoryReader
def main():
 os.sched_setaffinity(0,{26});cv2.setNumThreads(1)
 hashes={};n=0;decoded=0
 for rad,cfg in [(0,'strict9'),(2,'matched2')]:
  for key in ['0001','0012','0018']:
   with np.load(H/'captures/dev'/key/'observations.npz')as z:
    for l in [50,200]:
     cam=InventoryReader(rad);ref=PreHead();reader=GeometricRead(cfg)
     for im,t in zip(z['raw'+str(l)],z['centers']):
      a=cam.step(im,t,l);b=reader.step(ref.run(im,t,l))
      ar={q['id']:q['corners'] for q in a};br={q['id']:q['corners'] for q in b};assert ar==br,(rad,key,l,t)
      n+=1;decoded+=len(ar)
 write(H/'frontend-equivalence.json',dict(compared_frames=n,exact_detection_events=decoded,birth_radii=[0,2],matches='IDs and four float corner pairs exactly'))
if __name__=='__main__':main()
