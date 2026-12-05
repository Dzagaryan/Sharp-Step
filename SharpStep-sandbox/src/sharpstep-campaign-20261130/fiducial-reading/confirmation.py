import os,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2,torch
from paths import H,NEW,read
from render_tags import render_one
from experiment import shot
def lane(job):
 i,items=job;os.sched_setaffinity(0,{(26,27,28)[i]});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 for s in items:
  key=s['clip_id']
  while not (NEW/'outcomes'/(key+'.json')).exists():time.sleep(.4)
  render_one('fresh',s);shot('fresh',key);print('complete',key,flush=True)
if __name__=='__main__':
 clips=read(NEW/'design.json')['clips']
 with ProcessPoolExecutor(3) as ex:list(ex.map(lane,[(i,clips[i::3]) for i in range(3)]))
