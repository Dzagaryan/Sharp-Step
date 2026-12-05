import os,sys
from concurrent.futures import ProcessPoolExecutor
from signals import DES,main,H
def lane(job):
 i,work=job;os.sched_setaffinity(0,{(10,12,14)[i]})
 for ds,n in work:
  if (H/'derived'/n/'source.json').exists():continue
  main(ds,n);print(ds,n,flush=True)
if __name__=='__main__':
 split=sys.argv[1:];rows=[(ds,m) for ds in ['grandtour','jeplo'] for set_ in split for m in DES[ds][set_]]
 with ProcessPoolExecutor(3) as ex:list(ex.map(lane,[(i,rows[i::3]) for i in range(3)]))
