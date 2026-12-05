from reader import *
from pathlib import Path
import json
results={}
for mid in (0,25,244,586):
 for rot in range(4):
  im=np.full((216,384),255,'uint8');im[55:135,140:220]=np.rot90(cv2.aruco.generateImageMarker(DICT,mid,80),rot).copy()
  q=np.array([[139.5,54.5],[219.5,54.5],[219.5,134.5],[139.5,134.5]],'f4')
  gt=np.roll(q,rot,axis=0);m=decode(unwrap(im,q),0);assert m[:2]==(mid,rot)
  for cfg in ('stock','strict','tight','clahe'):
   r=Reader(cfg,True).step(im);assert len(r)==1 and r[0]['id']==mid
   assert abs(np.array(r[0]['corners'])-gt).max()<2
results.update(opencv=cv2.__version__,stock_dictionary_maxCorrectionBits=DICT.maxCorrectionBits,ids=N,orientation_cases=16,methods=4)
Path('reader-check.json').write_text(json.dumps(results,indent=2)+'\n')
